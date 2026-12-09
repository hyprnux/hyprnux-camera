// SPDX-License-Identifier: GPL-2.0-only
/*
 * Out of kernel test of the hm1092 illuminator logic.
 *
 * hm1092-ir-test.sh copies the HM1092_IR_ defines and the hm1092_ir_
 * functions out of drivers/hm1092/hm1092.c, word for word, into
 * hm1092-ir-extract.c, which this file includes. Below are stand-ins for
 * the kernel calls they make: a clock that only moves when the test says
 * so, one delayed work run by the test, a LED that records every pulse, a
 * mutex that checks it is held. Nothing touches a device.
 *
 * Every pulse is checked: lit only while the stream runs and the
 * illuminator is armed, at most 50 ms long, at least 100 ms after the
 * previous pulse start, and never started more than 10 s after the stream
 * start or the last accepted keepalive.
 */
#include <errno.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef long long s64;
typedef s64 ktime_t;

#define USEC_PER_MSEC	1000LL
#define NSEC_PER_MSEC	1000000LL
#define LED_OFF		0

#define container_of(ptr, type, member) \
	((type *)((char *)(ptr) - offsetof(type, member)))

struct device { int unused; };
struct led_classdev { int brightness; int max_brightness; };
struct mutex { bool held; };
struct work_struct { int unused; };
struct delayed_work { struct work_struct work; };
struct workqueue_struct { int unused; };

static struct workqueue_struct highpri_wq;
#define system_highpri_wq (&highpri_wq)

struct hm1092 {
	struct device *dev;
	struct led_classdev *ir_led;
	struct mutex ir_lock;
	struct delayed_work ir_work;
	ktime_t ir_on_time;
	ktime_t ir_deadline;
	bool ir_armed;
	bool ir_wanted;
	bool ir_on;
	bool ir_failed;
	bool ir_kept;
};

/* --- the world the extracted code sees */
static ktime_t now_ns;
static bool work_pending;
static ktime_t work_due;
static s64 latency_ns;		/* added to every work run */

static struct device dev;
static struct led_classdev led = { .max_brightness = 1 };
static struct hm1092 hm;

/* What the test watches */
static bool streaming;
static ktime_t ref_ns;		/* stream start or last accepted keepalive */
static ktime_t pulse_start = -1;
static ktime_t last_pulse_start = -1;
static int pulses;
static s64 lit_ns;
static char last_msg[160];
static int failures;

#define CHECK(cond, ...) do {						\
	if (!(cond)) {							\
		failures++;						\
		printf("  ECHEC l. %d: ", __LINE__);			\
		printf(__VA_ARGS__);					\
		printf("\n");						\
	}								\
} while (0)

static ktime_t ktime_get(void) { return now_ns; }
static ktime_t ktime_add_ms(ktime_t t, s64 ms) { return t + ms * NSEC_PER_MSEC; }
static bool ktime_after(ktime_t a, ktime_t b) { return a > b; }
static s64 ktime_us_delta(ktime_t a, ktime_t b) { return (a - b) / 1000; }
static s64 ktime_ms_delta(ktime_t a, ktime_t b) { return (a - b) / NSEC_PER_MSEC; }
static unsigned long msecs_to_jiffies(unsigned int ms) { return ms; } /* HZ 1000 */
static struct delayed_work *to_delayed_work(struct work_struct *w)
{
	return container_of(w, struct delayed_work, work);
}
static const char *str_on_off(bool v) { return v ? "on" : "off"; }

static void mutex_lock(struct mutex *m)
{
	CHECK(!m->held, "mutex pris deux fois");
	m->held = true;
}
static void mutex_unlock(struct mutex *m)
{
	CHECK(m->held, "mutex rendu sans être pris");
	m->held = false;
}
#define lockdep_assert_held(m) CHECK((m)->held, "verrou non tenu")

static bool queue_delayed_work(struct workqueue_struct *wq,
			       struct delayed_work *dw, unsigned long j)
{
	(void)wq; (void)dw;
	if (work_pending)
		return false;
	work_pending = true;
	work_due = now_ns + (s64)j * NSEC_PER_MSEC + latency_ns;
	return true;
}
static bool cancel_delayed_work_sync(struct delayed_work *dw)
{
	bool was = work_pending;

	(void)dw;
	work_pending = false;
	return was;
}

static void led_record(int v)
{
	if (v && !led.brightness) {
		CHECK(streaming, "LED allumée hors flux à %lld ms", now_ns / NSEC_PER_MSEC);
		CHECK(hm.ir_armed, "LED allumée sans être armée");
		CHECK(!ktime_after(now_ns, ktime_add_ms(ref_ns, 10000)),
		      "impulsion à %lld ms, plus de 10 s après la référence %lld ms",
		      now_ns / NSEC_PER_MSEC, ref_ns / NSEC_PER_MSEC);
		if (last_pulse_start >= 0)
			CHECK(now_ns - last_pulse_start >= 100 * NSEC_PER_MSEC,
			      "deux impulsions à %lld ns d écart",
			      now_ns - last_pulse_start);
		pulse_start = now_ns;
		last_pulse_start = now_ns;
		pulses++;
	} else if (!v && led.brightness) {
		CHECK(now_ns - pulse_start <= 50 * NSEC_PER_MSEC,
		      "impulsion de %lld us", (now_ns - pulse_start) / 1000);
		lit_ns += now_ns - pulse_start;
	}
	led.brightness = v;
}
static int led_set_brightness_sync(struct led_classdev *l, int v)
{
	(void)l;
	led_record(v);
	return 0;
}
static void led_set_brightness(struct led_classdev *l, int v)
{
	(void)l;
	led_record(v);
}

static void log_msg(const char *fmt, ...)
{
	va_list ap;

	va_start(ap, fmt);
	vsnprintf(last_msg, sizeof(last_msg), fmt, ap);
	va_end(ap);
}
#define dev_info(d, ...) ((void)(d), log_msg(__VA_ARGS__))
#define dev_err(d, ...) ((void)(d), log_msg(__VA_ARGS__))

#include "hm1092-ir-extract.c"

/* --- the test's own steps */
static void run_until_ms(s64 ms)
{
	ktime_t end = ms * NSEC_PER_MSEC;

	while (work_pending && work_due <= end) {
		now_ns = work_due;
		work_pending = false;
		hm1092_ir_work(&hm.ir_work.work);
	}
	now_ns = end;
}

static void reset_world(s64 latency_us)
{
	memset(&hm, 0, sizeof(hm));
	hm.dev = &dev;
	hm.ir_led = &led;
	led.brightness = 0;
	now_ns = 0;	/* @ir_on_time is 0 too: the first pulse waits 100 ms */
	work_pending = false;
	latency_ns = latency_us * 1000;
	streaming = false;
	ref_ns = 0;
	pulse_start = last_pulse_start = -1;
	pulses = 0;
	lit_ns = 0;
	last_msg[0] = 0;
}

static void stream_start(void)
{
	streaming = true;
	ref_ns = now_ns;
	hm1092_ir_arm(&hm);
}

static void stream_stop(void)
{
	hm1092_ir_disarm(&hm);
	CHECK(!led.brightness, "LED allumée après l arrêt du flux");
	streaming = false;
}

static int beat(void)
{
	int ret = hm1092_ir_keepalive(&hm);

	if (!ret)
		ref_ns = now_ns;
	return ret;
}

static void report(const char *name, int before)
{
	last_msg[strcspn(last_msg, "\n")] = 0;
	printf("%s: %s (%d impulsions, dernière à %lld ms, allumée %lld ms, journal « %s »)\n",
	       failures == before ? "OK" : "ECHEC", name, pulses,
	       last_pulse_start / NSEC_PER_MSEC, lit_ns / NSEC_PER_MSEC,
	       last_msg);
}

/* 1. As today: no keepalive, the illuminator stops 10 s after the start. */
static void t_sans_battement(s64 latency_us)
{
	int before = failures;

	reset_world(latency_us);
	hm1092_ir_request(&hm, true);
	stream_start();
	run_until_ms(15000);
	CHECK(last_pulse_start <= 10000 * NSEC_PER_MSEC &&
	      last_pulse_start > 9800 * NSEC_PER_MSEC,
	      "dernière impulsion à %lld ms", last_pulse_start / NSEC_PER_MSEC);
	CHECK(!hm.ir_armed, "toujours armé après 10 s");
	CHECK(!strcmp(last_msg, "IR illuminator stopped after 10000 ms of streaming\n"),
	      "journal changé: %s", last_msg);
	CHECK(!led.brightness, "LED allumée à la fin");
	stream_stop();
	report(latency_us ? "sans battement, latence 7 ms" : "sans battement (comme aujourd hui)", before);
}

/* 2. A keepalive every 5 s for 60 s, then none. */
static void t_battement_puis_silence(void)
{
	int before = failures;
	s64 t;

	reset_world(0);
	hm1092_ir_request(&hm, true);
	stream_start();
	for (t = 5000; t <= 60000; t += 5000) {
		run_until_ms(t);
		CHECK(beat() == 0, "battement refusé à %lld ms", t);
	}
	run_until_ms(59990);
	CHECK(hm.ir_armed && last_pulse_start > 59800 * NSEC_PER_MSEC,
	      "plus d impulsion avant 60 s (dernière %lld ms)",
	      last_pulse_start / NSEC_PER_MSEC);
	run_until_ms(80000);
	CHECK(last_pulse_start <= 70000 * NSEC_PER_MSEC &&
	      last_pulse_start > 69800 * NSEC_PER_MSEC,
	      "dernière impulsion à %lld ms, attendu juste avant 70000",
	      last_pulse_start / NSEC_PER_MSEC);
	CHECK(!strcmp(last_msg, "IR illuminator stopped 10000 ms after the last keepalive\n"),
	      "journal: %s", last_msg);
	CHECK(pulses >= 690 && pulses <= 701, "%d impulsions sur 70 s", pulses);
	stream_stop();
	report("battement toutes les 5 s puis silence", before);
}

/* 3. A keepalive just before the limit counts; one after it does not. */
static void t_avant_apres_echeance(void)
{
	int before = failures;

	reset_world(0);
	hm1092_ir_request(&hm, true);
	stream_start();
	run_until_ms(9999);
	CHECK(beat() == 0, "battement à 9999 ms refusé");
	run_until_ms(19999);
	CHECK(beat() == 0, "battement à 19999 ms refusé");
	run_until_ms(29999);
	CHECK(last_pulse_start > 29800 * NSEC_PER_MSEC, "trou avant 29999 ms");
	run_until_ms(30200);
	CHECK(!hm.ir_armed, "armé après 29999 + 200 ms");
	CHECK(beat() == -ETIME, "battement après l échéance accepté");
	run_until_ms(45000);
	CHECK(last_pulse_start <= 29999 * NSEC_PER_MSEC,
	      "impulsion après l échéance: %lld ms", last_pulse_start / NSEC_PER_MSEC);
	/* The limit passed while nothing asked for the illuminator. */
	hm1092_ir_request(&hm, false);
	stream_stop();
	stream_start();
	run_until_ms(45000 + 10500);
	CHECK(beat() == -ETIME, "battement accepté 10,5 s après le départ");
	hm1092_ir_request(&hm, true);
	run_until_ms(60000);
	CHECK(last_pulse_start <= 29999 * NSEC_PER_MSEC,
	      "LED rallumée après l échéance par la demande: %lld ms",
	      last_pulse_start / NSEC_PER_MSEC);
	stream_stop();
	report("battement juste avant puis après l échéance", before);
}

/* 4. Stream stop: off at once, a keepalive after it fails, a new start
 * starts a new 10 s with no keepalive left over. */
static void t_arret_du_flux(void)
{
	int before = failures;
	int n;

	reset_world(0);
	hm1092_ir_request(&hm, true);
	CHECK(beat() == -ETIME, "battement avant tout flux accepté");
	stream_start();
	run_until_ms(2000);
	CHECK(beat() == 0, "battement refusé");
	run_until_ms(3020);	/* in the middle of a pulse */
	CHECK(led.brightness, "pas d impulsion en cours à 3020 ms");
	stream_stop();
	CHECK(!led.brightness && !work_pending, "LED ou travail actif après l arrêt");
	CHECK(beat() == -ETIME, "battement après l arrêt accepté");
	n = pulses;
	run_until_ms(20000);
	CHECK(pulses == n, "impulsion sans flux");
	stream_start();		/* 20 s */
	run_until_ms(40000);
	CHECK(last_pulse_start <= 30000 * NSEC_PER_MSEC &&
	      last_pulse_start > 29800 * NSEC_PER_MSEC,
	      "nouveau flux: dernière impulsion à %lld ms",
	      last_pulse_start / NSEC_PER_MSEC);
	CHECK(!strcmp(last_msg, "IR illuminator stopped after 10000 ms of streaming\n"),
	      "journal du nouveau flux: %s", last_msg);
	stream_stop();
	report("arrêt du flux", before);
}

/* 5. Keepalives every millisecond: same pulses, same duty cycle. */
static void t_battements_serres(void)
{
	int before = failures;
	s64 t;

	reset_world(0);
	hm1092_ir_request(&hm, true);
	stream_start();
	for (t = 1; t <= 30000; t++) {
		run_until_ms(t);
		CHECK(beat() == 0, "battement refusé à %lld ms", t);
	}
	CHECK(pulses >= 299 && pulses <= 301, "%d impulsions sur 30 s", pulses);
	CHECK(lit_ns <= 30000 * NSEC_PER_MSEC / 2, "allumée %lld ms sur 30 s",
	      lit_ns / NSEC_PER_MSEC);
	run_until_ms(45000);
	CHECK(last_pulse_start <= 40000 * NSEC_PER_MSEC, "après la fin des battements");
	stream_stop();
	report("battements toutes les 1 ms", before);
}

/* 6. Keepalive with the illuminator off, then switched on. */
static void t_battement_lampe_eteinte(void)
{
	int before = failures;

	reset_world(0);
	stream_start();
	run_until_ms(8000);
	CHECK(beat() == 0, "battement refusé lampe éteinte");
	CHECK(pulses == 0, "impulsion sans demande");
	run_until_ms(12000);
	hm1092_ir_request(&hm, true);
	run_until_ms(20000);
	CHECK(last_pulse_start <= 18000 * NSEC_PER_MSEC &&
	      last_pulse_start > 17800 * NSEC_PER_MSEC && pulses >= 59 && pulses <= 61,
	      "%d impulsions, dernière %lld ms", pulses, last_pulse_start / NSEC_PER_MSEC);
	stream_stop();
	report("battement lampe éteinte puis allumée", before);
}

int main(void)
{
	t_sans_battement(0);
	t_sans_battement(7000);
	t_battement_puis_silence();
	t_avant_apres_echeance();
	t_arret_du_flux();
	t_battements_serres();
	t_battement_lampe_eteinte();
	printf("%s: %d échec(s)\n", failures ? "TEST IR ECHEC" : "TEST IR OK", failures);
	return failures ? 1 : 0;
}
