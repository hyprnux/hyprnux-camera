// SPDX-License-Identifier: GPL-2.0-only
/*
 * Himax HM1092 monochrome infrared image sensor driver
 *
 * The sensor has a 1280x720 pixel array and streams a single 648x368 10-bit
 * mode at 30fps over a 1-lane MIPI CSI-2 link. It provides the infrared
 * stream used for face authentication.
 *
 * The device is ACPI-enumerated with HID HIMX1092 and is reached over I2C.
 * It was developed against a laptop whose camera path is an IPU7 image
 * processor, where the sensor sits behind a vision bridge device. That
 * bridge is a control-plane device only: it transfers sensor ownership away
 * from the firmware and applies the ACPI SSDB MIPI configuration at its own
 * probe time, but it is not a member of the media graph and this driver has
 * no dependency on it. The sensor was verified to stream with the bridge
 * driver's configuration call disabled.
 *
 * Copyright (C) 2026 Jake Steinman <j@xxxxxxxxxxxxxxxx>
 */

#include <linux/acpi.h>
#include <linux/clk.h>
#include <linux/delay.h>
#include <linux/gpio/consumer.h>
#include <linux/i2c.h>
#include <linux/ktime.h>
#include <linux/leds.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pm_runtime.h>
#include <linux/property.h>
#include <linux/regulator/consumer.h>
#include <linux/string_choices.h>
#include <linux/types.h>
#include <linux/version.h>
#include <linux/workqueue.h>

#include <media/v4l2-async.h>
#include <media/v4l2-cci.h>
#include <media/v4l2-common.h>
#include <media/v4l2-ctrls.h>
#include <media/v4l2-fwnode.h>
#include <media/v4l2-subdev.h>

/* Chip identification. The silicon reports 0x1091, not 0x1092. */
#define HM1092_CHIP_ID			0x1091
#define HM1092_REG_CHIP_ID_H		CCI_REG8(0x0000)
#define HM1092_REG_CHIP_ID_L		CCI_REG8(0x0001)

/* Mode control */
#define HM1092_REG_MODE_SELECT		CCI_REG8(0x0100)
#define HM1092_MODE_STANDBY		0x00
#define HM1092_MODE_STREAMING		0x01

/* Group hold: every runtime control group is committed by writing 1 here. */
#define HM1092_REG_COMMAND_UPDATE	CCI_REG8(0x0104)

/* Exposure, 16-bit coarse integration time split over two 8-bit registers. */
#define HM1092_REG_EXPOSURE_H		CCI_REG8(0x0202)
#define HM1092_REG_EXPOSURE_L		CCI_REG8(0x0203)
#define HM1092_EXPOSURE_MIN		2
#define HM1092_EXPOSURE_MAX		720
/*
 * Defaults MUST match the state the init table's tail leaves behind
 * (0x0202/0x0203 = 0x00/0xb4, 0x0205 = 0x00, 0x020e/0x020f = 0x01/0x00).
 * The control handler setup at stream-on writes these to the sensor, so any
 * other value silently changes the configuration away from the only one this
 * silicon is known to stream with.
 */
#define HM1092_EXPOSURE_DEFAULT		180
#define HM1092_EXPOSURE_STEP		1

/* Analog gain */
#define HM1092_REG_ANALOG_GAIN		CCI_REG8(0x0205)
#define HM1092_AGAIN_MIN		0
#define HM1092_AGAIN_MAX		0xff
#define HM1092_AGAIN_DEFAULT		0
#define HM1092_AGAIN_STEP		1

/* Digital gain, 16-bit split over two 8-bit registers. */
#define HM1092_REG_DIGITAL_GAIN_H	CCI_REG8(0x020e)
#define HM1092_REG_DIGITAL_GAIN_L	CCI_REG8(0x020f)
#define HM1092_DGAIN_MIN		0x0100
/*
 * Local change (2026-11-13, not from the original author): 0x03ff, as in the
 * later public revision (v8) of this driver, which reports black frames above.
 */
#define HM1092_DGAIN_MAX		0x03ff
#define HM1092_DGAIN_DEFAULT		0x0100
#define HM1092_DGAIN_STEP		1

/* Test pattern */
#define HM1092_REG_TEST_PATTERN		CCI_REG8(0x0601)
#define HM1092_TEST_PATTERN_OFF		0x00
#define HM1092_TEST_PATTERN_ON		0x01

/*
 * Local change (2026-11-16, not from the original author): image orientation,
 * the MIPI CCS image_orientation register: bit 0 mirrors horizontally, bit 1
 * flips vertically. The init table leaves 0x03 (both) and the frames of the
 * measured module come out rotated by 180 degrees. V4L2_CID_HFLIP and
 * V4L2_CID_VFLIP write this register after the init table, at every stream
 * start and while streaming. Their defaults (both 0, register 0x00) differ on
 * purpose from the init table: they give the image upright, which matches
 * the sensor rotation of 0 that the firmware reports. The two controls reach
 * all four orientations without a rebuild. The sensor is monochrome, so a
 * flip does not change the media bus code.
 */
#define HM1092_REG_ORIENTATION		CCI_REG8(0x0101)
#define HM1092_ORIENTATION_HFLIP	BIT(0)
#define HM1092_ORIENTATION_VFLIP	BIT(1)

/*
 * Fixed output geometry.
 *
 * Every shipping module variant of this sensor streams 648x368 and nothing
 * else; the larger resolutions advertised by the vendor reference board are
 * not validated by production firmware and are not reachable through the
 * bridge. The exposed mode is the 2x2-binned window plus overscan:
 *
 *   648 = 640 + 8 columns of overscan past the binned 1280
 *   368 = 360 + 8 rows of overscan past the binned 720
 */
#define HM1092_NATIVE_WIDTH		1280
#define HM1092_NATIVE_HEIGHT		720
#define HM1092_WIDTH			648
#define HM1092_HEIGHT			368

/*
 * Line length and frame length programmed by the initialisation sequence:
 * HTS is 0x0654 in 0x0342/0x0343 and VTS is 0x02e5 in 0x0340/0x0341. The
 * blanking controls are derived from these so that userspace computing a frame
 * duration from HBLANK/VBLANK gets the timing the sensor actually runs at.
 */
#define HM1092_HTS			1620
#define HM1092_VTS			741
#define HM1092_HBLANK			(HM1092_HTS - HM1092_WIDTH)
#define HM1092_VBLANK			(HM1092_VTS - HM1092_HEIGHT)

/*
 * The sensor is physically monochrome and MEDIA_BUS_FMT_Y10_1X10 would be the
 * honest description of its output. SGRBG10 is reported instead because the
 * vendor pipeline configuration for this part declares bayer_order=GRBG, and
 * the IPU firmware graph is selected from that declaration; the mono data is
 * carried unchanged either way, and consumers ignore the Bayer order.
 *
 * This is a compatibility choice, not a hardware constraint: the IPU CSI-2
 * receiver does accept Y10. If a maintainer prefers Y10 here, the change is
 * mechanical on the driver side, but it needs a matching change wherever the
 * vendor graph configuration is consumed.
 *
 * Local change (2026-11-13, not from the original author): Y10 is reported,
 * so that no consumer takes this infrared sensor for a colour camera. This
 * build is not used with the vendor graph configuration.
 */
#define HM1092_MBUS_CODE		MEDIA_BUS_FMT_Y10_1X10

/* MIPI CSI-2 */
#define HM1092_LANES			1

/*
 * V4L2_CID_LINK_FREQ is the DDR clock, i.e. half the per-lane bit rate.
 *
 * The sensor's mode descriptor declares 360,960,000 as the per-lane BIT RATE
 * for 648x368 at 30fps over one RAW10 lane, so the link frequency is
 * 180,480,000. Publishing the bit rate instead makes the receiver program the
 * D-PHY at roughly 721 Mbps against a sensor transmitting at roughly
 * 361 Mbps: the clock lane toggles but no packet ever validates and no frame
 * is ever received. This constant is load bearing.
 */
#define HM1092_LINK_FREQ_180MHZ		180480000ULL

/* pixel_rate = link_freq * 2 (DDR) * lanes / bits per pixel */
#define HM1092_PIXEL_RATE \
	(HM1092_LINK_FREQ_180MHZ * 2 * HM1092_LANES / 10)

/* Time the sensor needs after power-on before it answers on the bus. */
#define HM1092_POWER_ON_DELAY_MS	20

/*
 * Local change (2026-11-13, not from the original author): the init table
 * below programs the PLL for a 19.2 MHz external clock, giving the 180.48 MHz
 * link frequency. Probe refuses any other clock rate.
 */
#define HM1092_EXTCLK_FREQ		19200000UL

/*
 * Local change (2026-11-15, not from the original author): limits of the
 * infrared flood illuminator.
 *
 * No eye-safety figure is published for the illuminator of this sensor. The
 * only public figures come from the first device tree based submission of an
 * HM1092 driver to linux-media (June 2026): its flash LED is fired for at
 * most 50 ms, a limit the flash controller enforces in hardware, and fired
 * again every 100 ms while streaming. The same limits are kept here, in
 * software: a pulse starts at most every HM1092_IR_PERIOD_MS and may last at
 * most HM1092_IR_PULSE_MAX_MS, so the illuminator is never lit more than half
 * of the time. A pulse is switched off after HM1092_IR_PULSE_ON_MS; the
 * margin up to the maximum absorbs scheduling latency, and a pulse found
 * longer than the maximum stops the illuminator until the next stream start.
 *
 * The sensor offers no frame or exposure signal to this driver, so pulses
 * are not synchronised with the exposure: frames may be fully, partly or not
 * lit.
 *
 * No pulse starts later than HM1092_IR_STREAM_MAX_MS after the stream start,
 * so that a consumer which stops reading frames without stopping the stream
 * does not keep the illuminator pulsing. This value is not from a published
 * source.
 *
 * Local change (2026-11-16, not from the original author): a client that
 * wants the illuminator for longer presses HM1092_CID_IR_KEEPALIVE, a button
 * control of this subdev, while it still reads frames. Each press, while the
 * stream runs and before the limit is reached, moves the limit to
 * HM1092_IR_STREAM_MAX_MS after the press, never further. A client that does
 * not press it sees no change: the illuminator stops HM1092_IR_STREAM_MAX_MS
 * after the stream start. A press after the limit, or outside a stream, does
 * nothing and fails with -ETIME: only a new stream start arms the
 * illuminator again. Pulse length and period are unchanged.
 */
#define HM1092_IR_PERIOD_MS		100
#define HM1092_IR_PULSE_MAX_MS		50
#define HM1092_IR_PULSE_ON_MS		40
#define HM1092_IR_STREAM_MAX_MS		10000

/* Local change (2026-11-16): driver private, outside every reserved range. */
#define HM1092_CID_IR_KEEPALIVE		(V4L2_CID_USER_BASE + 0x1f00)

/*
 * Sensor initialisation sequence, 238 entries, reproduced verbatim - both
 * values and order.
 *
 * Provenance: the sequence was extracted from the register table embedded in
 * the vendor-supplied Windows driver hm1092.sys
 * (the vendor's camera imaging driver package, version 81.26100.0.13),
 * at offset 0x26B34 of its .rdata section, where it is stored as 16-byte
 * entries. It was cross-checked against a USB/I2C bus capture of that driver
 * programming this silicon, and the two agree.
 *
 * It configures the 648x368 30fps mode and leaves the sensor in standby, ready
 * for the single terminal stream-on in hm1092_enable_streams().
 *
 * Entries that look redundant are not: the 0x0104 write pairs, the repeated
 * trailing auto-exposure groups and the second write of 0x4b20 are all part of
 * the captured sequence. Do not deduplicate, reorder, or fold the consecutive
 * 8-bit halves of 16-bit registers (0x0202/0x0203, 0x0340/0x0341, 0x0342/
 * 0x0343, 0x0344..0x034f, 0x020e/0x020f) into CCI_REG16 entries: that would
 * coalesce two I2C transactions into one auto-incrementing burst and no longer
 * match the sequence the sensor is known to accept.
 */
static const struct cci_reg_sequence hm1092_init_regs[] = {
	{ CCI_REG8(0x0100), 0x00 },
	{ CCI_REG8(0x0103), 0x00 },
	{ CCI_REG8(0x0000), 0x00 },
	{ CCI_REG8(0x0101), 0x00 },
	{ CCI_REG8(0x0202), 0x02 },
	{ CCI_REG8(0x0203), 0xe5 },
	{ CCI_REG8(0x0307), 0x00 },
	{ CCI_REG8(0x0309), 0x01 },
	{ CCI_REG8(0x030a), 0x05 },
	{ CCI_REG8(0x030d), 0x0a },
	{ CCI_REG8(0x030f), 0x5e },
	{ CCI_REG8(0x0310), 0x00 },
	{ CCI_REG8(0x0340), 0x03 },
	{ CCI_REG8(0x0341), 0x1e },
	{ CCI_REG8(0x0342), 0x05 },
	{ CCI_REG8(0x0343), 0xe4 },
	{ CCI_REG8(0x0350), 0x53 },
	{ CCI_REG8(0x0387), 0x01 },
	{ CCI_REG8(0x3110), 0x02 },
	{ CCI_REG8(0x3735), 0xe2 },
	{ CCI_REG8(0x3704), 0x04 },
	{ CCI_REG8(0x4001), 0x00 },
	{ CCI_REG8(0x4002), 0x2b },
	{ CCI_REG8(0x4024), 0x40 },
	{ CCI_REG8(0x4131), 0x01 },
	{ CCI_REG8(0x4132), 0x20 },
	{ CCI_REG8(0x4265), 0x02 },
	{ CCI_REG8(0x4b04), 0x01 },
	{ CCI_REG8(0x4b0e), 0x0e },
	{ CCI_REG8(0x4b18), 0x00 },
	{ CCI_REG8(0x4b20), 0x9e },
	{ CCI_REG8(0x4b31), 0x06 },
	{ CCI_REG8(0x4b3b), 0x02 },
	{ CCI_REG8(0x4b3e), 0x00 },
	{ CCI_REG8(0x4b44), 0x0c },
	{ CCI_REG8(0x4b45), 0x01 },
	{ CCI_REG8(0x4b47), 0x00 },
	{ CCI_REG8(0x5004), 0x40 },
	{ CCI_REG8(0x5005), 0x28 },
	{ CCI_REG8(0x5006), 0x40 },
	{ CCI_REG8(0x5007), 0x28 },
	{ CCI_REG8(0x5010), 0x20 },
	{ CCI_REG8(0x5011), 0x00 },
	{ CCI_REG8(0x5013), 0x03 },
	{ CCI_REG8(0x5015), 0xb3 },
	{ CCI_REG8(0x501d), 0x4c },
	{ CCI_REG8(0x5098), 0x00 },
	{ CCI_REG8(0x5099), 0x11 },
	{ CCI_REG8(0x509b), 0x03 },
	{ CCI_REG8(0x50a0), 0x30 },
	{ CCI_REG8(0x50a2), 0x0b },
	{ CCI_REG8(0x50a6), 0x00 },
	{ CCI_REG8(0x50a7), 0x00 },
	{ CCI_REG8(0x50aa), 0x22 },
	{ CCI_REG8(0x50ab), 0x07 },
	{ CCI_REG8(0x50ac), 0x24 },
	{ CCI_REG8(0x50ad), 0x07 },
	{ CCI_REG8(0x50ae), 0x20 },
	{ CCI_REG8(0x50af), 0x40 },
	{ CCI_REG8(0x50b3), 0x04 },
	{ CCI_REG8(0x50b4), 0x00 },
	{ CCI_REG8(0x50b7), 0x00 },
	{ CCI_REG8(0x50b8), 0x70 },
	{ CCI_REG8(0x50b9), 0xff },
	{ CCI_REG8(0x50ba), 0xff },
	{ CCI_REG8(0x50bb), 0x14 },
	{ CCI_REG8(0x50cb), 0x21 },
	{ CCI_REG8(0x50d5), 0xe0 },
	{ CCI_REG8(0x50d7), 0x12 },
	{ CCI_REG8(0x50dd), 0x00 },
	{ CCI_REG8(0x50e8), 0x00 },
	{ CCI_REG8(0x50ea), 0x74 },
	{ CCI_REG8(0x50fa), 0x02 },
	{ CCI_REG8(0x5100), 0x03 },
	{ CCI_REG8(0x5101), 0x13 },
	{ CCI_REG8(0x5102), 0x23 },
	{ CCI_REG8(0x5103), 0x33 },
	{ CCI_REG8(0x5104), 0x43 },
	{ CCI_REG8(0x5105), 0x42 },
	{ CCI_REG8(0x5106), 0x40 },
	{ CCI_REG8(0x5118), 0x00 },
	{ CCI_REG8(0x5119), 0x00 },
	{ CCI_REG8(0x511a), 0x00 },
	{ CCI_REG8(0x511b), 0x00 },
	{ CCI_REG8(0x511c), 0x00 },
	{ CCI_REG8(0x511d), 0x00 },
	{ CCI_REG8(0x511e), 0x00 },
	{ CCI_REG8(0x5130), 0x13 },
	{ CCI_REG8(0x5131), 0x23 },
	{ CCI_REG8(0x5132), 0x33 },
	{ CCI_REG8(0x5133), 0x43 },
	{ CCI_REG8(0x5134), 0x42 },
	{ CCI_REG8(0x5135), 0x40 },
	{ CCI_REG8(0x5136), 0x40 },
	{ CCI_REG8(0x5148), 0x01 },
	{ CCI_REG8(0x5149), 0x01 },
	{ CCI_REG8(0x514a), 0x01 },
	{ CCI_REG8(0x514b), 0x01 },
	{ CCI_REG8(0x514c), 0x01 },
	{ CCI_REG8(0x514d), 0x01 },
	{ CCI_REG8(0x514e), 0x01 },
	{ CCI_REG8(0x51c0), 0x00 },
	{ CCI_REG8(0x51c1), 0x81 },
	{ CCI_REG8(0x51c2), 0xec },
	{ CCI_REG8(0x51c3), 0x00 },
	{ CCI_REG8(0x51c4), 0x55 },
	{ CCI_REG8(0x51c5), 0x44 },
	{ CCI_REG8(0x51c6), 0x00 },
	{ CCI_REG8(0x51c7), 0x81 },
	{ CCI_REG8(0x51c8), 0xec },
	{ CCI_REG8(0x51c9), 0x00 },
	{ CCI_REG8(0x51ca), 0x55 },
	{ CCI_REG8(0x51cb), 0x24 },
	{ CCI_REG8(0x51cc), 0x00 },
	{ CCI_REG8(0x51cd), 0x81 },
	{ CCI_REG8(0x51ce), 0xec },
	{ CCI_REG8(0x51cf), 0x00 },
	{ CCI_REG8(0x51d0), 0x54 },
	{ CCI_REG8(0x51d1), 0x24 },
	{ CCI_REG8(0x51d2), 0x00 },
	{ CCI_REG8(0x51d3), 0x81 },
	{ CCI_REG8(0x51d4), 0xec },
	{ CCI_REG8(0x51d5), 0x00 },
	{ CCI_REG8(0x51d6), 0x53 },
	{ CCI_REG8(0x51d7), 0x14 },
	{ CCI_REG8(0x51d8), 0x00 },
	{ CCI_REG8(0x51d9), 0x81 },
	{ CCI_REG8(0x51da), 0xec },
	{ CCI_REG8(0x51db), 0x00 },
	{ CCI_REG8(0x51dc), 0x53 },
	{ CCI_REG8(0x51dd), 0x14 },
	{ CCI_REG8(0x51e0), 0x09 },
	{ CCI_REG8(0x51e1), 0x03 },
	{ CCI_REG8(0x51e2), 0x04 },
	{ CCI_REG8(0x51e3), 0x03 },
	{ CCI_REG8(0x51e4), 0x08 },
	{ CCI_REG8(0x51e5), 0x07 },
	{ CCI_REG8(0x51e6), 0x08 },
	{ CCI_REG8(0x51e7), 0x07 },
	{ CCI_REG8(0x51e8), 0x04 },
	{ CCI_REG8(0x51e9), 0x46 },
	{ CCI_REG8(0x51ea), 0x43 },
	{ CCI_REG8(0x51eb), 0x62 },
	{ CCI_REG8(0x51ec), 0x61 },
	{ CCI_REG8(0x51ed), 0x00 },
	{ CCI_REG8(0x51ee), 0x00 },
	{ CCI_REG8(0x5200), 0x60 },
	{ CCI_REG8(0x5201), 0x80 },
	{ CCI_REG8(0x5202), 0x00 },
	{ CCI_REG8(0x5203), 0x01 },
	{ CCI_REG8(0x5206), 0x80 },
	{ CCI_REG8(0x5208), 0x0b },
	{ CCI_REG8(0x5209), 0x0c },
	{ CCI_REG8(0x520c), 0x15 },
	{ CCI_REG8(0x520d), 0x40 },
	{ CCI_REG8(0x5214), 0x28 },
	{ CCI_REG8(0x5215), 0x04 },
	{ CCI_REG8(0x5216), 0x02 },
	{ CCI_REG8(0x5217), 0x01 },
	{ CCI_REG8(0x5218), 0x07 },
	{ CCI_REG8(0x521e), 0x01 },
	{ CCI_REG8(0x5282), 0xff },
	{ CCI_REG8(0x5283), 0x03 },
	{ CCI_REG8(0x0202), 0x01 },
	{ CCI_REG8(0x0203), 0x68 },
	{ CCI_REG8(0x0340), 0x02 },
	{ CCI_REG8(0x0341), 0xe4 },
	{ CCI_REG8(0x0342), 0x06 },
	{ CCI_REG8(0x0343), 0x54 },
	{ CCI_REG8(0x0344), 0x00 },
	{ CCI_REG8(0x0345), 0x00 },
	{ CCI_REG8(0x0346), 0x00 },
	{ CCI_REG8(0x0347), 0x00 },
	{ CCI_REG8(0x0348), 0x05 },
	{ CCI_REG8(0x0349), 0x0d },
	{ CCI_REG8(0x034a), 0x02 },
	{ CCI_REG8(0x034b), 0xdd },
	{ CCI_REG8(0x034c), 0x02 },
	{ CCI_REG8(0x034d), 0x88 },
	{ CCI_REG8(0x034e), 0x01 },
	{ CCI_REG8(0x034f), 0x70 },
	{ CCI_REG8(0x0383), 0x00 },
	{ CCI_REG8(0x0387), 0x10 },
	{ CCI_REG8(0x0390), 0x03 },
	{ CCI_REG8(0x4800), 0xac },
	{ CCI_REG8(0x0104), 0x01 },
	{ CCI_REG8(0x0104), 0x00 },
	{ CCI_REG8(0x4801), 0xae },
	{ CCI_REG8(0x4b20), 0x9e },
	{ CCI_REG8(0x0101), 0x03 },
	{ CCI_REG8(0x0340), 0x02 },
	{ CCI_REG8(0x0341), 0xe5 },
	{ CCI_REG8(0x0202), 0x00 },
	{ CCI_REG8(0x0203), 0xae },
	{ CCI_REG8(0x0205), 0x00 },
	{ CCI_REG8(0x020e), 0x01 },
	{ CCI_REG8(0x020f), 0x00 },
	{ CCI_REG8(0x0104), 0x01 },
	{ CCI_REG8(0x0340), 0x02 },
	{ CCI_REG8(0x0341), 0xe5 },
	{ CCI_REG8(0x0202), 0x00 },
	{ CCI_REG8(0x0203), 0xa1 },
	{ CCI_REG8(0x0205), 0x00 },
	{ CCI_REG8(0x020e), 0x01 },
	{ CCI_REG8(0x020f), 0x00 },
	{ CCI_REG8(0x0104), 0x01 },
	{ CCI_REG8(0x0340), 0x02 },
	{ CCI_REG8(0x0341), 0xe5 },
	{ CCI_REG8(0x0202), 0x00 },
	{ CCI_REG8(0x0203), 0x85 },
	{ CCI_REG8(0x0205), 0x00 },
	{ CCI_REG8(0x020e), 0x01 },
	{ CCI_REG8(0x020f), 0x00 },
	{ CCI_REG8(0x0104), 0x01 },
	{ CCI_REG8(0x0340), 0x02 },
	{ CCI_REG8(0x0341), 0xe5 },
	{ CCI_REG8(0x0202), 0x00 },
	{ CCI_REG8(0x0203), 0x80 },
	{ CCI_REG8(0x0205), 0x00 },
	{ CCI_REG8(0x020e), 0x01 },
	{ CCI_REG8(0x020f), 0x00 },
	{ CCI_REG8(0x0104), 0x01 },
	{ CCI_REG8(0x0340), 0x02 },
	{ CCI_REG8(0x0341), 0xe5 },
	{ CCI_REG8(0x0202), 0x00 },
	{ CCI_REG8(0x0203), 0x91 },
	{ CCI_REG8(0x0205), 0x00 },
	{ CCI_REG8(0x020e), 0x01 },
	{ CCI_REG8(0x020f), 0x00 },
	{ CCI_REG8(0x0104), 0x01 },
	{ CCI_REG8(0x0340), 0x02 },
	{ CCI_REG8(0x0341), 0xe5 },
	{ CCI_REG8(0x0202), 0x00 },
	{ CCI_REG8(0x0203), 0xb4 },
	{ CCI_REG8(0x0205), 0x00 },
	{ CCI_REG8(0x020e), 0x01 },
	{ CCI_REG8(0x020f), 0x00 },
	{ CCI_REG8(0x0104), 0x01 },
};

/**
 * struct hm1092 - HM1092 sensor device instance
 * @sd: V4L2 sub-device
 * @pad: media pad for the single source pad
 * @ctrl_handler: V4L2 control handler, whose lock also serialises the subdev
 *		  state and therefore every register access
 * @dev: the underlying I2C device, used for logging and runtime PM
 * @regmap: CCI register map for 16-bit register addresses
 * @dvdd: digital core supply, may be NULL
 * @avdd: analogue supply, may be NULL
 * @dovdd: I/O supply, may be NULL
 * @extclk: external reference clock, may be NULL
 * @reset: optional active-low reset GPIO, may be NULL
 * @ir_led: infrared flood illuminator LED, NULL when the platform has none or
 *	    when it cannot be driven within known limits
 * @ir_lock: serialises every write to @ir_led and the illuminator state
 * @ir_work: switches each illuminator pulse on and off
 * @ir_on_time: when the last pulse was switched on
 * @ir_deadline: no pulse starts after this time
 * @ir_armed: the sensor streams and the illuminator may pulse; cleared by
 *	      every stream stop, power off and limit violation
 * @ir_wanted: V4L2_CID_ILLUMINATORS_1 asks for the illuminator
 * @ir_on: @ir_led was last switched on successfully
 * @ir_failed: a write to @ir_led failed; it is never switched on again
 * @ir_kept: HM1092_CID_IR_KEEPALIVE moved @ir_deadline since the stream start
 * @hflip: V4L2_CID_HFLIP, master of the orientation cluster
 * @vflip: V4L2_CID_VFLIP, second control of the orientation cluster
 * @test_pattern: V4L2_CID_TEST_PATTERN, written again once streaming
 *
 * Local change (2026-11-13, not from the original author): the IR flood
 * illuminator GPIO ("ir-led") is removed. The @reset kernel-doc line is local.
 *
 * Local change (2026-11-15, not from the original author): the @ir_ members.
 * @ir_kept is from 2026-11-16.
 *
 * Local change (2026-11-16, not from the original author): @hflip and @vflip,
 * kept next to each other for v4l2_ctrl_cluster().
 */
struct hm1092 {
	struct v4l2_subdev sd;
	struct media_pad pad;
	struct v4l2_ctrl_handler ctrl_handler;

	struct device *dev;
	struct regmap *regmap;

	struct regulator *dvdd;
	struct regulator *avdd;
	struct regulator *dovdd;

	struct clk *extclk;

	struct gpio_desc *reset;

	struct led_classdev *ir_led;
	struct mutex ir_lock; /* serialises @ir_led writes and ir_ state */
	struct delayed_work ir_work;
	ktime_t ir_on_time;
	ktime_t ir_deadline;
	bool ir_armed;
	bool ir_wanted;
	bool ir_on;
	bool ir_failed;
	bool ir_kept;

	struct v4l2_ctrl *hflip;
	struct v4l2_ctrl *vflip;
	struct v4l2_ctrl *test_pattern;
};

static inline struct hm1092 *to_hm1092(struct v4l2_subdev *sd)
{
	return container_of(sd, struct hm1092, sd);
}

/*
 * Local change (2026-11-15, not from the original author).
 *
 * Switch the illuminator LED. It is only switched on while armed and never
 * after a failure. A failed write leaves its state unknown: the illuminator
 * is then never switched on again, and the LED core is asked to switch it off
 * through its own deferred path as a second attempt.
 */
static int hm1092_ir_set(struct hm1092 *hm, bool on)
{
	int ret;

	lockdep_assert_held(&hm->ir_lock);

	if (on && (!hm->ir_armed || hm->ir_failed))
		return -EPERM;

	ret = led_set_brightness_sync(hm->ir_led,
				      on ? hm->ir_led->max_brightness : LED_OFF);
	if (!ret) {
		hm->ir_on = on;
		return 0;
	}

	dev_err(hm->dev, "failed to switch IR illuminator %s: %d\n",
		str_on_off(on), ret);

	hm->ir_failed = true;
	hm->ir_on = false;
	led_set_brightness(hm->ir_led, LED_OFF);

	return ret;
}

/*
 * Local change (2026-11-15, not from the original author).
 *
 * One run per pulse edge. The run that ends a pulse checks how long it
 * lasted; the run that starts a pulse checks that the stream still allows
 * it, that the stream limit is not reached and that a full period has passed
 * since the previous pulse started, whatever woke it up. The start time is
 * taken before the switch-on write and the length after the switch-off
 * write, so a measured pulse is never shorter than the real one.
 */
static void hm1092_ir_work(struct work_struct *work)
{
	struct hm1092 *hm = container_of(to_delayed_work(work), struct hm1092,
					 ir_work);
	unsigned int delay_ms;
	ktime_t now;
	s64 elapsed;

	mutex_lock(&hm->ir_lock);

	if (hm->ir_on) {
		if (hm1092_ir_set(hm, false))
			goto out_unlock;

		elapsed = ktime_us_delta(ktime_get(), hm->ir_on_time);
		if (elapsed > HM1092_IR_PULSE_MAX_MS * USEC_PER_MSEC) {
			dev_err(hm->dev,
				"IR pulse lasted %lld us, illuminator stopped\n",
				elapsed);
			hm->ir_armed = false;
			goto out_unlock;
		}

		delay_ms = HM1092_IR_PERIOD_MS - HM1092_IR_PULSE_ON_MS;
	} else {
		if (!hm->ir_armed || !hm->ir_wanted || hm->ir_failed)
			goto out_unlock;

		now = ktime_get();
		if (ktime_after(now, hm->ir_deadline)) {
			if (hm->ir_kept)
				dev_info(hm->dev,
					 "IR illuminator stopped %d ms after the last keepalive\n",
					 HM1092_IR_STREAM_MAX_MS);
			else
				dev_info(hm->dev,
					 "IR illuminator stopped after %d ms of streaming\n",
					 HM1092_IR_STREAM_MAX_MS);
			hm->ir_armed = false;
			goto out_unlock;
		}

		elapsed = ktime_ms_delta(now, hm->ir_on_time);
		if (elapsed < HM1092_IR_PERIOD_MS) {
			delay_ms = HM1092_IR_PERIOD_MS - elapsed;
		} else {
			hm->ir_on_time = ktime_get();
			if (hm1092_ir_set(hm, true))
				goto out_unlock;

			delay_ms = HM1092_IR_PULSE_ON_MS;
		}
	}

	queue_delayed_work(system_highpri_wq, &hm->ir_work,
			   msecs_to_jiffies(delay_ms));

out_unlock:
	mutex_unlock(&hm->ir_lock);
}

/*
 * Local change (2026-11-15, not from the original author).
 *
 * Let the work start a pulse if the stream allows it. queue_delayed_work()
 * leaves an already queued run alone, so a request never shortens the time
 * between two pulses.
 */
static void hm1092_ir_kick(struct hm1092 *hm)
{
	lockdep_assert_held(&hm->ir_lock);

	if (hm->ir_armed && hm->ir_wanted && !hm->ir_failed)
		queue_delayed_work(system_highpri_wq, &hm->ir_work, 0);
}

/*
 * Local change (2026-11-15, not from the original author).
 *
 * Called once the sensor streams: from now on, and for at most
 * HM1092_IR_STREAM_MAX_MS, the illuminator may pulse if asked to.
 */
static void hm1092_ir_arm(struct hm1092 *hm)
{
	if (!hm->ir_led)
		return;

	mutex_lock(&hm->ir_lock);
	hm->ir_armed = true;
	hm->ir_kept = false;
	hm->ir_deadline = ktime_add_ms(ktime_get(), HM1092_IR_STREAM_MAX_MS);
	hm1092_ir_kick(hm);
	mutex_unlock(&hm->ir_lock);
}

/*
 * Local change (2026-11-16, not from the original author).
 *
 * HM1092_CID_IR_KEEPALIVE: the client still reads frames. While the stream
 * runs and the limit is not reached, the limit becomes
 * HM1092_IR_STREAM_MAX_MS after now, never later. Otherwise nothing changes
 * and -ETIME tells the client that only a new stream start arms the
 * illuminator again. Same lock as the pulse work and the stream stop: a
 * press either lands before the work checks the limit, or after the stream
 * stop and then finds the illuminator disarmed.
 */
static int hm1092_ir_keepalive(struct hm1092 *hm)
{
	ktime_t now;
	int ret = -ETIME;

	if (!hm->ir_led)
		return -ETIME;

	mutex_lock(&hm->ir_lock);
	now = ktime_get();
	if (hm->ir_armed && !hm->ir_failed &&
	    !ktime_after(now, hm->ir_deadline)) {
		hm->ir_deadline = ktime_add_ms(now, HM1092_IR_STREAM_MAX_MS);
		hm->ir_kept = true;
		ret = 0;
	}
	mutex_unlock(&hm->ir_lock);

	return ret;
}

/*
 * Local change (2026-11-15, not from the original author).
 *
 * Switch the illuminator off and keep it off until the next stream start.
 * Called whenever the stream stops, the sensor is powered off (runtime or
 * system suspend, failed probe) and the driver is removed. Must not be called
 * with @ir_lock held.
 */
static void hm1092_ir_disarm(struct hm1092 *hm)
{
	if (!hm->ir_led)
		return;

	mutex_lock(&hm->ir_lock);
	hm->ir_armed = false;
	hm1092_ir_set(hm, false);
	mutex_unlock(&hm->ir_lock);

	cancel_delayed_work_sync(&hm->ir_work);
}

/*
 * Local change (2026-11-15, not from the original author).
 *
 * V4L2_CID_ILLUMINATORS_1 only records the request; it takes effect while
 * the sensor streams, and switching it off is immediate.
 */
static void hm1092_ir_request(struct hm1092 *hm, bool wanted)
{
	if (!hm->ir_led)
		return;

	mutex_lock(&hm->ir_lock);
	hm->ir_wanted = wanted;
	if (wanted)
		hm1092_ir_kick(hm);
	else
		hm1092_ir_set(hm, false);
	mutex_unlock(&hm->ir_lock);

	if (!wanted)
		cancel_delayed_work_sync(&hm->ir_work);
}

/*
 * Local change (2026-11-16, not from the original author): register value of
 * each test pattern menu entry. Entry 1 keeps the original encoding (pattern
 * index above an enable bit, 0x03). Entry 2 writes the MIPI CCS solid colour
 * code (0x01), in case this sensor follows CCS here as it does for 0x0100,
 * 0x0101 and 0x0202: both can be tried without a rebuild.
 */
static u8 hm1092_test_pattern_reg(s32 val)
{
	switch (val) {
	case 1:
		return (1 << 1) | HM1092_TEST_PATTERN_ON;
	case 2:
		return HM1092_TEST_PATTERN_ON;
	default:
		return HM1092_TEST_PATTERN_OFF;
	}
}

static int hm1092_set_ctrl(struct v4l2_ctrl *ctrl)
{
	struct hm1092 *hm = container_of(ctrl->handler, struct hm1092,
					 ctrl_handler);
	int pm_ref;
	int ret = 0;

	/*
	 * Local change (2026-11-15, not from the original author): the
	 * illuminator request is not a sensor register; it is recorded whatever
	 * the power state and only acted upon while the sensor streams.
	 */
	if (ctrl->id == V4L2_CID_ILLUMINATORS_1) {
		hm1092_ir_request(hm, ctrl->val);
		return 0;
	}

	/* Local change (2026-11-16): a button, called at every press. */
	if (ctrl->id == HM1092_CID_IR_KEEPALIVE)
		return hm1092_ir_keepalive(hm);

	/*
	 * Control values are only written to the sensor while it is powered.
	 * Values set while it is suspended are applied by the control handler
	 * setup that hm1092_enable_streams() runs after resuming it.
	 */
	pm_ref = pm_runtime_get_if_in_use(hm->dev);
	if (pm_ref <= 0)
		return 0;

	/*
	 * The 16-bit controls are written as two 8-bit transactions rather
	 * than one CCI_REG16 burst, matching the vendor sequence.
	 */
	switch (ctrl->id) {
	case V4L2_CID_EXPOSURE:
		cci_write(hm->regmap, HM1092_REG_EXPOSURE_H,
			  ctrl->val >> 8, &ret);
		cci_write(hm->regmap, HM1092_REG_EXPOSURE_L,
			  ctrl->val & 0xff, &ret);
		break;
	case V4L2_CID_ANALOGUE_GAIN:
		cci_write(hm->regmap, HM1092_REG_ANALOG_GAIN, ctrl->val, &ret);
		break;
	case V4L2_CID_DIGITAL_GAIN:
		cci_write(hm->regmap, HM1092_REG_DIGITAL_GAIN_H,
			  ctrl->val >> 8, &ret);
		cci_write(hm->regmap, HM1092_REG_DIGITAL_GAIN_L,
			  ctrl->val & 0xff, &ret);
		break;
	case V4L2_CID_TEST_PATTERN:
		cci_write(hm->regmap, HM1092_REG_TEST_PATTERN,
			  hm1092_test_pattern_reg(ctrl->val), &ret);
		break;
	case V4L2_CID_HFLIP:
	case V4L2_CID_VFLIP:
		/*
		 * Local change (2026-11-16, not from the original author):
		 * one register for the cluster, called with its master.
		 */
		cci_write(hm->regmap, HM1092_REG_ORIENTATION,
			  (hm->hflip->val ? HM1092_ORIENTATION_HFLIP : 0) |
			  (hm->vflip->val ? HM1092_ORIENTATION_VFLIP : 0), &ret);
		break;
	default:
		ret = -EINVAL;
		break;
	}

	/*
	 * Commit the group. cci_write() skips the write when @ret is already
	 * set, so a failed data write never commits a partial group.
	 */
	cci_write(hm->regmap, HM1092_REG_COMMAND_UPDATE, 0x01, &ret);

	pm_runtime_put(hm->dev);

	/*
	 * Local change (2026-11-13, not from the original author): report a
	 * failed write instead of returning 0, so that a control the sensor did
	 * not take is not reported as applied and a failed control setup stops
	 * hm1092_enable_streams() before the stream-on write.
	 */
	return ret;
}

static const struct v4l2_ctrl_ops hm1092_ctrl_ops = {
	.s_ctrl = hm1092_set_ctrl,
};

/*
 * Local change (2026-11-16, not from the original author): v4l2-ctl and
 * libv4l2 name it illuminator_keepalive. A button calls hm1092_set_ctrl() at
 * every write; the control handler setup at stream start skips it.
 */
static const struct v4l2_ctrl_config hm1092_ir_keepalive_cfg = {
	.ops = &hm1092_ctrl_ops,
	.id = HM1092_CID_IR_KEEPALIVE,
	.name = "Illuminator Keepalive",
	.type = V4L2_CTRL_TYPE_BUTTON,
	.flags = V4L2_CTRL_FLAG_WRITE_ONLY | V4L2_CTRL_FLAG_EXECUTE_ON_WRITE,
};

static const s64 hm1092_link_freqs[] = {
	HM1092_LINK_FREQ_180MHZ,
};

static const char * const hm1092_test_pattern_menu[] = {
	"Disabled",
	"Solid Color",
	"Solid Color (CCS Code)",
};

static int hm1092_init_controls(struct hm1092 *hm)
{
	struct v4l2_ctrl_handler *handler = &hm->ctrl_handler;
	struct v4l2_fwnode_device_properties props;
	struct v4l2_ctrl *ctrl;
	int ret;

	ret = v4l2_ctrl_handler_init(handler, 14);
	if (ret)
		return ret;

	/*
	 * Local change (2026-11-15, not from the original author): off by
	 * default; only present when the illuminator can be driven.
	 */
	if (hm->ir_led)
		v4l2_ctrl_new_std(handler, &hm1092_ctrl_ops,
				  V4L2_CID_ILLUMINATORS_1, 0, 1, 1, 0);

	/*
	 * Local change (2026-11-16, not from the original author): the
	 * keepalive button, only with the illuminator.
	 */
	if (hm->ir_led)
		v4l2_ctrl_new_custom(handler, &hm1092_ir_keepalive_cfg, NULL);

	/*
	 * The sensor runs one fixed mode, so the blanking and rate controls
	 * describe that mode and are read-only.
	 */
	ctrl = v4l2_ctrl_new_std(handler, &hm1092_ctrl_ops, V4L2_CID_HBLANK,
				 HM1092_HBLANK, HM1092_HBLANK, 1,
				 HM1092_HBLANK);
	if (ctrl)
		ctrl->flags |= V4L2_CTRL_FLAG_READ_ONLY;

	ctrl = v4l2_ctrl_new_std(handler, &hm1092_ctrl_ops, V4L2_CID_VBLANK,
				 HM1092_VBLANK, HM1092_VBLANK, 1,
				 HM1092_VBLANK);
	if (ctrl)
		ctrl->flags |= V4L2_CTRL_FLAG_READ_ONLY;

	ctrl = v4l2_ctrl_new_int_menu(handler, &hm1092_ctrl_ops,
				      V4L2_CID_LINK_FREQ,
				      ARRAY_SIZE(hm1092_link_freqs) - 1, 0,
				      hm1092_link_freqs);
	if (ctrl)
		ctrl->flags |= V4L2_CTRL_FLAG_READ_ONLY;

	ctrl = v4l2_ctrl_new_std(handler, &hm1092_ctrl_ops,
				 V4L2_CID_PIXEL_RATE, HM1092_PIXEL_RATE,
				 HM1092_PIXEL_RATE, 1, HM1092_PIXEL_RATE);
	if (ctrl)
		ctrl->flags |= V4L2_CTRL_FLAG_READ_ONLY;

	v4l2_ctrl_new_std(handler, &hm1092_ctrl_ops, V4L2_CID_EXPOSURE,
			  HM1092_EXPOSURE_MIN, HM1092_EXPOSURE_MAX,
			  HM1092_EXPOSURE_STEP, HM1092_EXPOSURE_DEFAULT);

	v4l2_ctrl_new_std(handler, &hm1092_ctrl_ops, V4L2_CID_ANALOGUE_GAIN,
			  HM1092_AGAIN_MIN, HM1092_AGAIN_MAX,
			  HM1092_AGAIN_STEP, HM1092_AGAIN_DEFAULT);

	v4l2_ctrl_new_std(handler, &hm1092_ctrl_ops, V4L2_CID_DIGITAL_GAIN,
			  HM1092_DGAIN_MIN, HM1092_DGAIN_MAX,
			  HM1092_DGAIN_STEP, HM1092_DGAIN_DEFAULT);

	hm->test_pattern =
		v4l2_ctrl_new_std_menu_items(handler, &hm1092_ctrl_ops,
					     V4L2_CID_TEST_PATTERN,
					     ARRAY_SIZE(hm1092_test_pattern_menu) - 1,
					     0, 0, hm1092_test_pattern_menu);

	/*
	 * Local change (2026-11-16, not from the original author): orientation
	 * controls, both 0 by default (image upright, see
	 * HM1092_REG_ORIENTATION). One cluster: they share one register, written
	 * once per change.
	 */
	hm->hflip = v4l2_ctrl_new_std(handler, &hm1092_ctrl_ops,
				      V4L2_CID_HFLIP, 0, 1, 1, 0);
	hm->vflip = v4l2_ctrl_new_std(handler, &hm1092_ctrl_ops,
				      V4L2_CID_VFLIP, 0, 1, 1, 0);
	if (hm->hflip && hm->vflip)
		v4l2_ctrl_cluster(2, &hm->hflip);

	ret = v4l2_fwnode_device_parse(hm->dev, &props);
	if (ret)
		goto err_free;

	ret = v4l2_ctrl_new_fwnode_properties(handler, &hm1092_ctrl_ops,
					      &props);
	if (ret)
		goto err_free;

	if (handler->error) {
		ret = handler->error;
		goto err_free;
	}

	hm->sd.ctrl_handler = handler;

	return 0;

err_free:
	v4l2_ctrl_handler_free(handler);

	return ret;
}

static int hm1092_enum_mbus_code(struct v4l2_subdev *sd,
				 struct v4l2_subdev_state *state,
				 struct v4l2_subdev_mbus_code_enum *code)
{
	if (code->index > 0)
		return -EINVAL;

	code->code = HM1092_MBUS_CODE;

	return 0;
}

static int hm1092_enum_frame_size(struct v4l2_subdev *sd,
				  struct v4l2_subdev_state *state,
				  struct v4l2_subdev_frame_size_enum *fse)
{
	if (fse->index > 0 || fse->code != HM1092_MBUS_CODE)
		return -EINVAL;

	fse->min_width = HM1092_WIDTH;
	fse->max_width = HM1092_WIDTH;
	fse->min_height = HM1092_HEIGHT;
	fse->max_height = HM1092_HEIGHT;

	return 0;
}

static int hm1092_set_format(struct v4l2_subdev *sd,
#if LINUX_VERSION_CODE >= KERNEL_VERSION(7, 4, 0)
			     const struct v4l2_subdev_client_info *ci,
#endif
			     struct v4l2_subdev_state *state,
			     struct v4l2_subdev_format *fmt)
{
	struct v4l2_mbus_framefmt *mf;

	mf = v4l2_subdev_state_get_format(state, fmt->pad);
	if (!mf)
		return -EINVAL;

	/* The sensor has exactly one mode; the requested format is ignored. */
	mf->width = HM1092_WIDTH;
	mf->height = HM1092_HEIGHT;
	mf->code = HM1092_MBUS_CODE;
	mf->field = V4L2_FIELD_NONE;
	mf->colorspace = V4L2_COLORSPACE_RAW;
	mf->ycbcr_enc = V4L2_YCBCR_ENC_DEFAULT;
	mf->quantization = V4L2_QUANTIZATION_DEFAULT;
	mf->xfer_func = V4L2_XFER_FUNC_NONE;

	fmt->format = *mf;

	return 0;
}

static int hm1092_enable_streams(struct v4l2_subdev *sd,
				 struct v4l2_subdev_state *state, u32 pad,
				 u64 streams_mask)
{
	struct hm1092 *hm = to_hm1092(sd);
	int ret;

	ret = pm_runtime_resume_and_get(hm->dev);
	if (ret)
		return ret;

	ret = cci_multi_reg_write(hm->regmap, hm1092_init_regs,
				  ARRAY_SIZE(hm1092_init_regs), NULL);
	if (ret) {
		dev_err(hm->dev, "init sequence failed: %d\n", ret);
		goto err_rpm;
	}

	ret = __v4l2_ctrl_handler_setup(&hm->ctrl_handler);
	if (ret) {
		dev_err(hm->dev, "control setup failed: %d\n", ret);
		goto err_rpm;
	}

	ret = cci_write(hm->regmap, HM1092_REG_MODE_SELECT,
			HM1092_MODE_STREAMING, NULL);
	if (ret) {
		dev_err(hm->dev, "stream start failed: %d\n", ret);
		goto err_rpm;
	}

	/*
	 * Local change (2026-11-16, not from the original author): the test
	 * pattern and the orientation are written again, and committed, once
	 * the sensor streams. Measured 2026-11-16: test pattern 1 read back
	 * as 1 before and after a stream, yet the frames were not uniform.
	 * Nothing in this driver writes 0x0601 after the control setup above,
	 * so the value is lost or ignored across the standby to streaming
	 * switch of 0x0100 (not proven). Writing it after that switch puts it
	 * in place whatever the sensor does at stream start. The orientation
	 * goes with it for the same reason. If the frames are still not
	 * uniform, menu entry 2 tries the other test pattern code.
	 */
	if (hm->test_pattern)
		cci_write(hm->regmap, HM1092_REG_TEST_PATTERN,
			  hm1092_test_pattern_reg(hm->test_pattern->cur.val),
			  &ret);
	if (hm->hflip && hm->vflip)
		cci_write(hm->regmap, HM1092_REG_ORIENTATION,
			  (hm->hflip->cur.val ? HM1092_ORIENTATION_HFLIP : 0) |
			  (hm->vflip->cur.val ? HM1092_ORIENTATION_VFLIP : 0),
			  &ret);
	cci_write(hm->regmap, HM1092_REG_COMMAND_UPDATE, 0x01, &ret);
	if (ret) {
		dev_err(hm->dev, "post stream-on writes failed: %d\n", ret);
		cci_write(hm->regmap, HM1092_REG_MODE_SELECT,
			  HM1092_MODE_STANDBY, NULL);
		goto err_rpm;
	}

	/*
	 * Local change (2026-11-15, not from the original author): the
	 * illuminator may pulse only from here, once the sensor streams.
	 */
	hm1092_ir_arm(hm);

	return 0;

err_rpm:
	pm_runtime_put(hm->dev);

	return ret;
}

static int hm1092_disable_streams(struct v4l2_subdev *sd,
				  struct v4l2_subdev_state *state, u32 pad,
				  u64 streams_mask)
{
	struct hm1092 *hm = to_hm1092(sd);
	int ret;

	/*
	 * Local change (2026-11-15, not from the original author): the
	 * illuminator goes off before the sensor stops streaming.
	 */
	hm1092_ir_disarm(hm);

	ret = cci_write(hm->regmap, HM1092_REG_MODE_SELECT,
			HM1092_MODE_STANDBY, NULL);
	if (ret)
		dev_err(hm->dev, "failed to stop streaming: %d\n", ret);

	pm_runtime_put(hm->dev);

	/*
	 * Never fail a stop. v4l2_subdev_disable_streams() only clears
	 * enabled_pads when this returns 0, so reporting the error would leave
	 * the core believing the pad still streams while the PM reference has
	 * already been dropped: the next enable is rejected with -EALREADY and
	 * a second disable underflows the reference count.
	 *
	 * Local change (2026-11-13, not from the original author): this comment
	 * is moved here from hm1092_set_ctrl(), and the stop now returns 0 as it
	 * says. The error is logged above; dropping the PM reference lets
	 * runtime PM power the sensor off whatever the I2C write did.
	 */
	return 0;
}

static int hm1092_init_state(struct v4l2_subdev *sd,
			     struct v4l2_subdev_state *state)
{
	struct v4l2_subdev_format fmt = {
		.which = V4L2_SUBDEV_FORMAT_TRY,
		.pad = 0,
	};

	/* Linux 7.4 adds ci; it may be NULL for in-kernel calls. */
#if LINUX_VERSION_CODE >= KERNEL_VERSION(7, 4, 0)
	return hm1092_set_format(sd, NULL, state, &fmt);
#else
	return hm1092_set_format(sd, state, &fmt);
#endif
}

/*
 * libcamera queries the selection rectangles to learn the sensor geometry;
 * without them it reports that the kernel driver needs fixing and falls back
 * to guessed defaults.
 *
 * NATIVE_SIZE is the full pixel array. The crop targets describe the streamed
 * window in the binned coordinate space the sensor outputs, which is the same
 * 648x368 the source pad reports.
 */
static int hm1092_get_selection(struct v4l2_subdev *sd,
#if LINUX_VERSION_CODE >= KERNEL_VERSION(7, 4, 0)
				const struct v4l2_subdev_client_info *ci,
#endif
				struct v4l2_subdev_state *sd_state,
				struct v4l2_subdev_selection *sel)
{
	if (sel->pad != 0)
		return -EINVAL;

	switch (sel->target) {
	case V4L2_SEL_TGT_CROP:
	case V4L2_SEL_TGT_CROP_DEFAULT:
	case V4L2_SEL_TGT_CROP_BOUNDS:
		sel->r.left = 0;
		sel->r.top = 0;
		sel->r.width = HM1092_WIDTH;
		sel->r.height = HM1092_HEIGHT;
		return 0;
	case V4L2_SEL_TGT_NATIVE_SIZE:
		sel->r.left = 0;
		sel->r.top = 0;
		sel->r.width = HM1092_NATIVE_WIDTH;
		sel->r.height = HM1092_NATIVE_HEIGHT;
		return 0;
	default:
		return -EINVAL;
	}
}

static const struct v4l2_subdev_video_ops hm1092_video_ops = {
	.s_stream = v4l2_subdev_s_stream_helper,
};

static const struct v4l2_subdev_pad_ops hm1092_pad_ops = {
	.enum_mbus_code = hm1092_enum_mbus_code,
	.enum_frame_size = hm1092_enum_frame_size,
	.get_fmt = v4l2_subdev_get_fmt,
	.set_fmt = hm1092_set_format,
	.get_selection = hm1092_get_selection,
	.enable_streams = hm1092_enable_streams,
	.disable_streams = hm1092_disable_streams,
};

static const struct v4l2_subdev_ops hm1092_subdev_ops = {
	.video = &hm1092_video_ops,
	.pad = &hm1092_pad_ops,
};

static const struct v4l2_subdev_internal_ops hm1092_internal_ops = {
	.init_state = hm1092_init_state,
};

static int hm1092_check_chip_id(struct hm1092 *hm)
{
	u64 hi, lo;
	u16 chip_id;
	int ret = 0;

	/*
	 * Read as two 8-bit transactions rather than one CCI_REG16 burst, so
	 * that the very first access this driver performs keeps the wire
	 * format the sensor is known to answer.
	 */
	cci_read(hm->regmap, HM1092_REG_CHIP_ID_H, &hi, &ret);
	cci_read(hm->regmap, HM1092_REG_CHIP_ID_L, &lo, &ret);
	if (ret) {
		/*
		 * Return -ENODEV for ANY I2C failure, never -ETIMEDOUT or
		 * -EPROBE_DEFER. The kernel retries deferred probes, and on the
		 * USB-attached I2C bridge this sensor sits behind, repeated I2C
		 * timeouts wedge the bus and take down every other device on
		 * it, including the working RGB camera.
		 */
		dev_err(hm->dev,
			"failed to read chip ID (sensor may not be powered): %d\n",
			ret);
		return -ENODEV;
	}

	chip_id = (hi << 8) | lo;
	if (chip_id != HM1092_CHIP_ID) {
		dev_err(hm->dev, "chip ID mismatch: expected 0x%04x, got 0x%04x\n",
			HM1092_CHIP_ID, chip_id);
		return -ENODEV;
	}

	dev_dbg(hm->dev, "chip ID confirmed: 0x%04x\n", chip_id);

	return 0;
}

static int hm1092_power_on(struct device *dev)
{
	struct v4l2_subdev *sd = dev_get_drvdata(dev);
	struct hm1092 *hm = to_hm1092(sd);
	int ret;

	if (hm->dovdd) {
		ret = regulator_enable(hm->dovdd);
		if (ret)
			return ret;
	}

	if (hm->avdd) {
		ret = regulator_enable(hm->avdd);
		if (ret)
			goto err_dovdd;
	}

	if (hm->dvdd) {
		ret = regulator_enable(hm->dvdd);
		if (ret)
			goto err_avdd;
	}

	/*
	 * Local change (2026-11-13, not from the original author): the delays
	 * of the later public revision (v8) of this driver: 3 ms after the
	 * supplies, 1 ms of clock with reset still held, then the 20 ms below
	 * (v8: 18 ms) after reset release. Reset is already held here: probe
	 * requests it asserted and hm1092_power_off() asserts it.
	 */
	fsleep(3000);

	ret = clk_prepare_enable(hm->extclk);
	if (ret)
		goto err_dvdd;

	fsleep(1000);

	/*
	 * On platforms where the INT3472 power-control device owns the sensor
	 * reset line (e.g. laptops with an IPU6 image processor), release it
	 * here.
	 */
	ret = gpiod_set_value_cansleep(hm->reset, 0);
	if (ret) {
		/*
		 * Local change (2026-11-13, not from the original author): the
		 * line goes through a USB bridge and can fail; power off again.
		 */
		dev_err(dev, "failed to release reset: %d\n", ret);
		goto err_clk;
	}

	/* Let the sensor boot after power-on before touching its registers. */
	msleep(HM1092_POWER_ON_DELAY_MS);

	return 0;

err_clk:
	clk_disable_unprepare(hm->extclk);
err_dvdd:
	if (hm->dvdd)
		regulator_disable(hm->dvdd);
err_avdd:
	if (hm->avdd)
		regulator_disable(hm->avdd);
err_dovdd:
	if (hm->dovdd)
		regulator_disable(hm->dovdd);

	return ret;
}

static int hm1092_power_off(struct device *dev)
{
	struct v4l2_subdev *sd = dev_get_drvdata(dev);
	struct hm1092 *hm = to_hm1092(sd);
	int ret;

	/*
	 * Local change (2026-11-15, not from the original author): the
	 * illuminator is never left lit once the sensor is powered off. This
	 * is also the system suspend path, which does not stop the stream.
	 */
	hm1092_ir_disarm(hm);

	/*
	 * Local change (2026-11-13, not from the original author): log a
	 * failed reset assert; the clock and supplies are cut anyway.
	 */
	ret = gpiod_set_value_cansleep(hm->reset, 1);
	if (ret)
		dev_err(dev, "failed to assert reset: %d\n", ret);
	clk_disable_unprepare(hm->extclk);

	if (hm->dvdd)
		regulator_disable(hm->dvdd);
	if (hm->avdd)
		regulator_disable(hm->avdd);
	if (hm->dovdd)
		regulator_disable(hm->dovdd);

	return 0;
}

/*
 * The supplies are optional: which of them exist depends on the camera module
 * variant and on what the platform's power-control device actually registers.
 * Only -ENODEV means "this board does not have it"; every other error is real.
 */
static int hm1092_get_regulator(struct hm1092 *hm, const char *id,
				struct regulator **out)
{
	struct regulator *reg;

	reg = devm_regulator_get_optional(hm->dev, id);
	if (IS_ERR(reg)) {
		if (PTR_ERR(reg) != -ENODEV)
			return dev_err_probe(hm->dev, PTR_ERR(reg),
					     "failed to get %s supply\n", id);
		reg = NULL;
	}

	*out = reg;

	return 0;
}

/*
 * Local change (2026-11-15, not from the original author).
 *
 * The infrared flood illuminator, when the platform has one, is an LED class
 * device that the INT3472 power-control device registers for this sensor
 * under the connection id "ir_flood". It is reserved to this driver: its
 * sysfs interface and any trigger are taken away, then it is switched off,
 * before the sensor is touched. Only an on/off LED is driven. An LED with an
 * adjustable level would leave the drive current to software, and no
 * eye-safe current is known for it here: such an LED is kept off and unused.
 */
static int hm1092_get_ir_led(struct hm1092 *hm)
{
	struct led_classdev *led;
	int ret;

	led = devm_led_get(hm->dev, "ir_flood");
	if (IS_ERR(led)) {
		if (PTR_ERR(led) == -ENOENT)
			return 0;
		return dev_err_probe(hm->dev, PTR_ERR(led),
				     "failed to get IR illuminator LED\n");
	}

	mutex_lock(&led->led_access);
	led_sysfs_disable(led);
	led_trigger_remove(led);
	ret = led_set_brightness_sync(led, LED_OFF);
	mutex_unlock(&led->led_access);
	if (ret)
		return dev_err_probe(hm->dev, ret,
				     "failed to switch IR illuminator off\n");

	if (led->max_brightness != 1) {
		dev_warn(hm->dev,
			 "IR illuminator has an adjustable level, not driven\n");
		return 0;
	}

	ret = devm_mutex_init(hm->dev, &hm->ir_lock);
	if (ret)
		return ret;

	INIT_DELAYED_WORK(&hm->ir_work, hm1092_ir_work);
	hm->ir_led = led;

	return 0;
}

/*
 * Validate what firmware says about the CSI-2 link against what this driver is
 * built to drive. Without this the driver publishes its own lane count and link
 * frequency unconditionally and probes "successfully" against a firmware
 * description that disagrees -- which is exactly how this part came to be
 * driven at twice its real line rate for three months, clock lane up and not a
 * single frame ever framed.
 */
static int hm1092_check_hwcfg(struct device *dev)
{
	struct v4l2_fwnode_endpoint bus_cfg = {
		.bus_type = V4L2_MBUS_CSI2_DPHY,
	};
	struct fwnode_handle *ep, *fwnode = dev_fwnode(dev);
	unsigned long link_freq_bitmap;
	int ret;

	ep = fwnode_graph_get_next_endpoint(fwnode, NULL);
	if (!ep)
		return dev_err_probe(dev, -EPROBE_DEFER,
				     "no endpoint found\n");

	ret = v4l2_fwnode_endpoint_alloc_parse(ep, &bus_cfg);
	fwnode_handle_put(ep);
	if (ret)
		return dev_err_probe(dev, ret, "failed to parse endpoint\n");

	if (bus_cfg.bus.mipi_csi2.num_data_lanes != HM1092_LANES) {
		ret = dev_err_probe(dev, -EINVAL,
				    "only %u data lane is supported, got %u\n",
				    HM1092_LANES,
				    bus_cfg.bus.mipi_csi2.num_data_lanes);
		goto out;
	}

	ret = v4l2_link_freq_to_bitmap(dev, bus_cfg.link_frequencies,
				       bus_cfg.nr_of_link_frequencies,
				       hm1092_link_freqs,
				       ARRAY_SIZE(hm1092_link_freqs),
				       &link_freq_bitmap);

out:
	v4l2_fwnode_endpoint_free(&bus_cfg);

	return ret;
}

static int hm1092_probe(struct i2c_client *client)
{
	struct device *dev = &client->dev;
	unsigned long extclk_freq = 0;
	struct hm1092 *hm;
	u32 prop_freq;
	int ret;

	ret = hm1092_check_hwcfg(dev);
	if (ret)
		return ret;

	hm = devm_kzalloc(dev, sizeof(*hm), GFP_KERNEL);
	if (!hm)
		return -ENOMEM;

	hm->dev = dev;

	v4l2_i2c_subdev_init(&hm->sd, client, &hm1092_subdev_ops);
	hm->sd.internal_ops = &hm1092_internal_ops;

	hm->regmap = devm_cci_regmap_init_i2c(client, 16);
	if (IS_ERR(hm->regmap))
		return dev_err_probe(dev, PTR_ERR(hm->regmap),
				     "failed to init CCI regmap\n");

	ret = hm1092_get_regulator(hm, "dvdd", &hm->dvdd);
	if (ret)
		return ret;

	ret = hm1092_get_regulator(hm, "avdd", &hm->avdd);
	if (ret)
		return ret;

	ret = hm1092_get_regulator(hm, "dovdd", &hm->dovdd);
	if (ret)
		return ret;

	hm->extclk = devm_clk_get_optional(dev, NULL);
	if (IS_ERR(hm->extclk))
		return dev_err_probe(dev, PTR_ERR(hm->extclk),
				     "failed to get external clock\n");

	/*
	 * Local change (2026-11-13, not from the original author): refuse a
	 * clock rate the init table was not written for, before any power-on
	 * or I2C access. Without a clock provider, the rate is read from the
	 * "clock-frequency" property; an unknown rate is refused too.
	 */
	if (hm->extclk)
		extclk_freq = clk_get_rate(hm->extclk);
	else if (!device_property_read_u32(dev, "clock-frequency", &prop_freq))
		extclk_freq = prop_freq;
	if (extclk_freq != HM1092_EXTCLK_FREQ)
		return dev_err_probe(dev, -EINVAL,
				     "external clock %lu Hz, only %lu Hz supported\n",
				     extclk_freq, HM1092_EXTCLK_FREQ);

	/* Optional active-low reset, provided by INT3472 on some platforms. */
	hm->reset = devm_gpiod_get_optional(dev, "reset", GPIOD_OUT_HIGH);
	if (IS_ERR(hm->reset))
		return dev_err_probe(dev, PTR_ERR(hm->reset),
				     "failed to get reset GPIO\n");

	/*
	 * Local change (2026-11-13, not from the original author): the "ir-led"
	 * illuminator GPIO is no longer requested.
	 *
	 * Local change (2026-11-15, not from the original author): the
	 * illuminator LED is taken here, before the sensor is powered, so that
	 * a deferred probe never follows an I2C access.
	 */
	ret = hm1092_get_ir_led(hm);
	if (ret)
		return ret;

	ret = hm1092_power_on(dev);
	if (ret)
		return dev_err_probe(dev, ret, "failed to power on sensor\n");

	ret = hm1092_check_chip_id(hm);
	if (ret)
		goto err_power;

	/*
	 * Leave the sensor in the state the first entry of the initialisation
	 * sequence assumes.
	 */
	ret = cci_write(hm->regmap, HM1092_REG_MODE_SELECT,
			HM1092_MODE_STANDBY, NULL);
	if (ret) {
		dev_err(dev, "failed to put sensor in standby: %d\n", ret);
		/*
		 * Local change (2026-11-13, not from the original author):
		 * -ENODEV for any I2C failure, as hm1092_check_chip_id() does.
		 */
		ret = -ENODEV;
		goto err_power;
	}

	ret = hm1092_init_controls(hm);
	if (ret) {
		dev_err(dev, "failed to init controls: %d\n", ret);
		goto err_power;
	}

	/*
	 * Share the control handler lock with the subdev state. The CCI regmap
	 * has locking disabled, so every register access must be serialised by
	 * the driver: this makes the control path and the streaming path take
	 * the same mutex.
	 */
	hm->sd.state_lock = hm->ctrl_handler.lock;

	hm->pad.flags = MEDIA_PAD_FL_SOURCE;
	hm->sd.flags |= V4L2_SUBDEV_FL_HAS_DEVNODE;
	hm->sd.entity.function = MEDIA_ENT_F_CAM_SENSOR;
	ret = media_entity_pads_init(&hm->sd.entity, 1, &hm->pad);
	if (ret) {
		dev_err(dev, "failed to init media entity: %d\n", ret);
		goto err_ctrl;
	}

	ret = v4l2_subdev_init_finalize(&hm->sd);
	if (ret) {
		dev_err(dev, "failed to finalize subdev init: %d\n", ret);
		goto err_media;
	}

	pm_runtime_set_active(dev);
	pm_runtime_enable(dev);

	ret = v4l2_async_register_subdev_sensor(&hm->sd);
	if (ret) {
		dev_err(dev, "failed to register v4l2 subdev: %d\n", ret);
		goto err_pm;
	}

	pm_runtime_idle(dev);

	return 0;

err_pm:
	pm_runtime_disable(dev);
	pm_runtime_set_suspended(dev);
	v4l2_subdev_cleanup(&hm->sd);
err_media:
	media_entity_cleanup(&hm->sd.entity);
err_ctrl:
	v4l2_ctrl_handler_free(&hm->ctrl_handler);
err_power:
	hm1092_power_off(dev);

	return ret;
}

static void hm1092_remove(struct i2c_client *client)
{
	struct v4l2_subdev *sd = i2c_get_clientdata(client);
	struct hm1092 *hm = to_hm1092(sd);

	/*
	 * Local change (2026-11-15, not from the original author): the
	 * illuminator is off before anything is released, whatever the
	 * runtime PM state. The LED keeps its sysfs interface disabled after
	 * the driver lets it go: nothing else is meant to light it. The pulse
	 * work is disabled first, so nothing can queue it again.
	 */
	if (hm->ir_led)
		disable_delayed_work_sync(&hm->ir_work);
	hm1092_ir_disarm(hm);

	v4l2_async_unregister_subdev(sd);
	v4l2_subdev_cleanup(sd);
	media_entity_cleanup(&sd->entity);
	v4l2_ctrl_handler_free(&hm->ctrl_handler);

	/*
	 * Release the rails runtime PM left enabled. Without this, every module
	 * reload leaks a use count on the digital supply: the devm-managed
	 * consumer is freed while still enabled, after which regulator_disable()
	 * can never reach zero and the rail never physically drops.
	 */
	pm_runtime_disable(&client->dev);
	if (!pm_runtime_status_suspended(&client->dev))
		hm1092_power_off(&client->dev);
	pm_runtime_set_suspended(&client->dev);
}

static DEFINE_RUNTIME_DEV_PM_OPS(hm1092_pm_ops, hm1092_power_off,
				 hm1092_power_on, NULL);

static const struct acpi_device_id hm1092_acpi_ids[] = {
	{ "HIMX1092" },
	{ }
};
MODULE_DEVICE_TABLE(acpi, hm1092_acpi_ids);

static struct i2c_driver hm1092_i2c_driver = {
	.driver = {
		.name = "hm1092",
		.pm = pm_ptr(&hm1092_pm_ops),
		.acpi_match_table = hm1092_acpi_ids,
		/*
		 * Local change (2026-11-13, not from the original author): no
		 * bind/unbind files in sysfs. An unbind while the subdev node is
		 * open or the sensor streams frees the driver data the V4L2
		 * core still uses.
		 */
		.suppress_bind_attrs = true,
	},
	.probe = hm1092_probe,
	.remove = hm1092_remove,
};
module_i2c_driver(hm1092_i2c_driver);

MODULE_AUTHOR("Jake Steinman <j@xxxxxxxxxxxxxxxx>");
MODULE_DESCRIPTION("Himax HM1092 monochrome IR image sensor driver");
MODULE_LICENSE("GPL");
