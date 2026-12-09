---
title: Built-in camera (Intel IPU6)
description: "What Hyprnux installs so that a laptop's Intel IPU6 camera works in browsers and video calls: the Hyprnux camera stack on the OV08X40, libcamera on the others, and why the light can stay off."
audience: user
---

# Built-in camera (Intel IPU6)

Many Intel laptops have a camera that Linux cannot use by itself. Hyprnux sets it up for you, so that it works in your browser and your video calls.

What you do yourself is in Settings: check that the camera works, choose how the picture looks and, on some laptops, turn on face recognition. A plain USB webcam needs none of this page.

## Use the camera in Settings

To check that the camera works, open the **Camera** page of Settings and press « Open preview »: the camera turns on and a window shows the picture.

To change how the picture looks, pick a « Preset » in the « Image » section: « None », « Relief », « Natural », « Vivid », « Faithful », « Contrasted » or « Contrast 1.15 ». The sliders « Brightness », « Contrast » and « Colors » just below go further, and a slider you move comes before the preset.

The other sections of the page, such as « Light », « Exposure » and « White balance », hold finer settings.

In your browser and in video calls, choose the camera named **Hyprnux Camera**; on the other laptops it keeps the name the laptop gives it, such as **Built-in Front Camera**. If your browser was open while the camera was being set up, restart it.

The small light next to the camera should come on while the camera films and go off after. A green camera dot also shows in the privacy indicator of the bar while an app uses the camera.

## Use face recognition in Settings

On a laptop with an infrared camera, Hyprnux installs face recognition and leaves it off: it is your choice. Once it is installed, Settings has a **Face** page.

To turn it on, open the **Face** page of Settings and turn on « Face recognition ».

To add your face, press « Add a face », sit facing the screen and turn your head slowly as Settings asks.

Then turn on « Unlock the screen » to look at the screen instead of typing your password. Your password always stays valid.

To remove a face, press the bin button next to it in the « Faces » list and confirm with « Delete ». To turn face recognition off, turn off « Face recognition ».

## For administrators

This part is for administrators, and for anyone who sets the camera up by hand: it holds every command.

Many Intel laptops have a camera on an Intel IPU6 imaging unit. Linux sees the sensor but gives no usable picture by itself. Hyprnux installs what makes the camera work in your browser and your video calls, and what it installs depends on the sensor:

- **An OmniVision OV08X40 sensor behind a small Intel bridge chip, the CVS:** the Hyprnux camera stack, a camera service of our own.
- **Any other IPU6 camera:** libcamera, a camera library, in a copy with Hyprnux fixes.

Your laptop has the OV08X40 behind the CVS if `lsusb` lists the bridge chip as `06cb:0701` and the driver `ov08x40` is loaded (`lsmod | grep ov08x40` prints a line). A plain USB webcam needs none of this page.

### What Hyprnux installs

#### On the OV08X40 behind the CVS

| Package | What it does |
|---------|--------------|
| `hyprnux-camera-stack` | The Hyprnux camera stack. One service reads the sensor and processes the picture on the Intel graphics; a second one, for each user, shows the camera in PipeWire as **Hyprnux Camera**. It also tells WirePlumber, which manages the PipeWire devices, not to look for libcamera cameras, so the camera shows once |
| `hyprnux-camera-dkms` | Corrected copies of two drivers, rebuilt by DKMS for each new 7.3 kernel. The sensor driver, `ov08x40`, no longer offers a small picture mode that gives a doubled, noisy image behind the bridge chip, so every size comes from the full 3856x2176 picture. The bridge chip's driver, `intel_cvs`, lets the chip drive the camera light, see [The camera light](#the-camera-light) |
| `hyprnux-camera-tuning` | The settings every IPU6 laptop shares: the browser settings below, a rule that hides the raw IPU6 entries, and a rule that lets only the system talk to the camera chips directly (through their I2C bus) |
| `hyprnux-camera-relay` | A second **Hyprnux Camera**, a virtual camera for the apps that open the camera device themselves, such as Discord and guvcview. It only films while an app uses it. See [Apps that read the camera device](#apps-that-read-the-camera-device) |

A Hyprnux installation does this by itself: the [hardware droplets](#the-hardware-droplets) install these packages at the first boots. To install them by hand, for example on an Arch you set up yourself, first [add the Hyprnux repository](https://docs.hyprnux.org/guides/install/#add-the-hyprnux-repository), then update the whole system, because a partial update is not supported, then install:

```bash
sudo pacman -Syu
sudo pacman -S hyprnux-camera-stack hyprnux-camera-dkms hyprnux-camera-relay
```

pacman adds `hyprnux-camera-tuning` and `linux-headers` with them. On a kernel other than Arch's `linux`, install that kernel's headers too, for example `linux-zen-headers`. If the laptop used libcamera before, remove it too: see [Remove libcamera](#remove-libcamera).

Then restart the computer. The restart is needed: the drivers load at boot, and so does the device of the virtual camera. The camera shows as **Hyprnux Camera** in every app that takes the camera from PipeWire, the service that carries sound and video between apps. Its settings, and how to change them in `~/.config/hyprnux/camera/config.toml`, are in `/usr/share/doc/hyprnux-camera-stack/config.md`. The **Camera** page of Settings changes the same settings.

The two corrected drivers are built for 7.3 kernels only, and only for a kernel whose headers are installed. On a kernel of another series, or without its headers, DKMS builds nothing and the kernel's own drivers load, with the light off, until Hyprnux updates `hyprnux-camera-dkms` for that series or the headers are installed. The fallback kernel of the installation image, `linux-lts`, has no headers and no corrected drivers either: the camera, and above all the infrared camera, is for the `linux` 7.3 kernel. When no installed kernel is of series 7.3, `hyprnux-camera-dkms` and `hyprnux-camera-ir-dkms` say so at each install and update.

With Secure Boot on, the kernel may refuse these DKMS drivers: they are signed with a key that nothing enrols. Keep Secure Boot off for now, see [Secure Boot](https://docs.hyprnux.org/guides/secure-boot/).

#### On the other IPU6 laptops

| Package | What it does |
|---------|--------------|
| `hyprnux-camera` | The camera library, libcamera, with Hyprnux fixes to the picture processing on the Intel graphics: less noisy pictures at small sizes, taken from the centre of the sensor. See [Why Hyprnux ships its own libcamera](#why-hyprnux-ships-its-own-libcamera) |
| `pipewire-libcamera` | Arch's PipeWire plugin that shows libcamera's cameras in PipeWire |
| `hyprnux-camera-tuning` | The same shared settings as above |

Install them with:

```bash
sudo pacman -S hyprnux-camera-tuning hyprnux-camera pipewire-libcamera
```

pacman offers to remove Arch's camera library (`libcamera`, `libcamera-ipa`, `libcamera-tools`, and `gst-plugin-libcamera` if it is installed): answer yes to each. With `--noconfirm` the answer is no, and the install stops. Then restart the computer. The camera shows under the name libcamera gives it, such as **Built-in Front Camera**.

### The hardware droplets

A hardware droplet is a small file that tells Hyprnux which hardware needs which packages. Three droplets choose the packages above, and two more serve the infrared camera:

| Droplet | On which laptops | What it asks for |
|---------|------------------|------------------|
| `camera-ipu6` | Every IPU6 laptop | `hyprnux-camera-tuning` |
| `camera-ov08x40-cvs` | The laptops that have the three parts below | `hyprnux-camera-dkms`, `hyprnux-camera-stack` and `hyprnux-camera-relay` |
| `camera-ipu6-libcamera` | Every other IPU6 laptop | `hyprnux-camera` and `pipewire-libcamera` |
| `camera-hm1092-ir` | The IPU6 laptops with the HM1092 infrared sensor (ACPI `HIMX1092`), on a 7.3 kernel or newer | `hyprnux-camera-ir-dkms`, the infrared sensor driver |
| `face-ipu6-hm1092` | The same laptops | `hyprnux-gaze` and `hyprnux-gaze-profile-ipu6-hm1092`, for face authentication |

| Part | Its ID |
|------|--------|
| The image processing unit | PCI `8086:7d19` |
| The camera sensor | ACPI `OVTI08F4` |
| The bridge chip in front of the sensor | ACPI `INTC10E0` (USB `06cb:0701`) |

On a laptop with all three parts, `camera-ov08x40-cvs` leaves `camera-ipu6-libcamera` out, so libcamera is never installed there. A laptop with the same sensor but no bridge chip gets libcamera: there, the corrected sensor driver would remove a picture size that works, and the camera stack does not know that laptop.

The droplets change nothing else. They install their packages; they write no settings file of their own and run no program. What each package changes is in [What Hyprnux installs](#what-hyprnux-installs).

Once their packages are installed, `camera-ov08x40-cvs` and `camera-hm1092-ir` check that DKMS built their drivers for every installed 7.3 kernel. What happens when it did not depends on why:

- **A 7.3 kernel is installed, but a driver is missing** (its headers are not installed, or the build failed): the droplet fails with a message that names the driver, the kernel and what to do. Its packages are removed and it is not marked as applied, so the next `hyprnux-droplet install` tries it again, up to three times at the first boots. The droplets that need it, face authentication among them, are not applied either.
- **No kernel of series 7.3 is installed** (a 7.4 kernel only, for example): the three droplets (`camera-ov08x40-cvs`, `camera-hm1092-ir`, `face-ipu6-hm1092`) install nothing and end with exit code 20, « not applicable »: the first boots count no attempt and do not try again. The colour camera droplet is not applied without its drivers either: on the kernel's own drivers the camera would work, but with its light off, and a camera that records with no light is not acceptable. It is applied, whole, once a 7.3 kernel is installed.

#### The infrared camera and face authentication

Some IPU6 laptops also have an infrared camera, with a Himax HM1092 sensor. Linux 7.3 has no driver for it, so `camera-hm1092-ir` installs one, rebuilt by DKMS for each 7.3 kernel. Face authentication reads this camera.

`face-ipu6-hm1092` installs face authentication on the same laptops: Gaze, and its settings for this camera. It is a droplet of its own, so that the infrared driver never waits for Gaze, and so that you can turn face authentication off and keep the driver. It does not turn face authentication on: it stays off until you turn it on. Face authentication is your choice. To turn it on, open the **Face** page of Settings and turn on « Face recognition »; you then add your face there and turn on « Unlock the screen ». Without the Settings app, face recognition stays off. The password always stays valid. The steps, and how to remove it, are in [Face droplet](https://github.com/hyprnux/hyprnux-droplet/blob/main/droplets/face-ipu6-hm1092/README.md).

To install it by hand, with the [Hyprnux repository added](https://docs.hyprnux.org/guides/install/#add-the-hyprnux-repository), after `sudo pacman -Syu`, and with a 7.3 kernel (the driver exists for no other):

```bash
sudo pacman -S hyprnux-camera-ir-dkms hyprnux-gaze hyprnux-gaze-profile-ipu6-hm1092
```

Restart the computer, then turn on « Face recognition » on the **Face** page of Settings and add your face. `hyprnux-camera-ir-dkms` brings the headers with it.

On a Hyprnux installation, the hardware droplets are applied by themselves at the first boots, once the first-boot assistant is done: a service updates the system, then applies each droplet that matches the laptop. A computer that did not go through the assistant (an Arch you installed yourself) never runs it: an administrator applies them with `sudo hyprnux-droplet install`, once the [Hyprnux repository is added](https://docs.hyprnux.org/guides/install/#add-the-hyprnux-repository) and after `sudo pacman -Syu`, then restarts. A plain `install` goes on after a droplet that fails: the droplets after it are still applied, one that needs the failed droplet is skipped and named in the output, and the exit code is 20 only when every droplet that failed has no kernel of series 7.3 (see above), 1 otherwise. Apply a droplet alone with `sudo hyprnux-droplet install --only <name>`. Restart the computer once they are applied: the drivers and the virtual camera load at boot.

A droplet that is already applied at another version than the one the system ships is brought to the shipped one (an upgrade, or a return to it when the shipped one is older): the next `sudo hyprnux-droplet install` or `upgrade` does it, and so does the first-boot service while its `firstboot-done` marker is not written. A computer whose marker is already written does not get it by itself: run `sudo hyprnux-droplet upgrade` (or `install`), then restart the computer. A laptop that applied `camera-ov08x40-cvs` version 2 (before the camera stack and the virtual camera were in it), or version 6 with no 7.3 kernel (applied then without the drivers, with the light off), is moved that way; with no 7.3 kernel installed the move stops before pacman (exit 20) and the laptop keeps what it has until one is. By hand, as an administrator, the same move is:

```bash
sudo hyprnux-droplet disable camera-ov08x40-cvs
sudo hyprnux-droplet install --only camera-ov08x40-cvs
```

then restart the computer. `disable` removes the packages that droplet installed and only those, so the kernel's own drivers come back until the second command installs the packages again.

Turning a droplet off removes the packages it installed, and only those: a camera package you installed yourself stays. Removing `hyprnux-camera-dkms` puts the kernel's own drivers back. The steps for administrators are in [Camera droplet](https://github.com/hyprnux/hyprnux-droplet/blob/main/droplets/camera-ov08x40-cvs/README.md).

#### Apps that read the camera device

Discord, guvcview and some Electron apps list the cameras themselves, from the kernel, and not from PipeWire. They would list dozens of raw "ipu6" entries and no picture. `hyprnux-camera-relay` adds one camera for them, also named **Hyprnux Camera**, that shows the same picture as the browsers get. It films only while an app watches it: at rest the sensor is stopped and the light is off. It needs no setting and no command: its own units start with the session, and it is the restart after the install that makes its device. Without a colour camera on the laptop, it waits and does nothing. Discord and guvcview started from the menu list only this camera. Its details are in `/usr/share/doc/hyprnux-camera-relay/README.md`.

### Browsers

Firefox, Zen and Chromium take the camera from PipeWire with these packages installed, and list one camera. Without them, a browser lists dozens of raw "ipu6" entries, none of which gives a picture. Restart the browser after the install.

- **Firefox and Zen:** the preference `media.webrtc.camera.allow-pipewire` is on by default. You can still turn it off in `about:config`.
- **Chromium:** the feature `WebRtcPipeWireCamera` is on for every user, through `/etc/chromium-flags.conf`. If your own `~/.config/chromium-flags.conf` has an `--enable-features` line, add `WebRtcPipeWireCamera` to it. If a `/etc/chromium-flags.conf` of your own already exists, pacman stops the install: rename it, install, then copy its lines into the new file.

Google Chrome and other browsers built on Chromium do not read that file. An app that opens the camera device itself, without PipeWire, still sees no picture. Starting it with `pw-v4l2 <app>` (package `pipewire-v4l2`) may give it one; this is not tested with these cameras.

### Why Hyprnux ships its own libcamera

This part is for the laptops that keep libcamera. On the OV08X40 behind the CVS, the Hyprnux camera stack takes its place.

libcamera is the library that turns the sensor's raw data into a picture, on the Intel graphics. With the OV08X40 sensor, the version Arch ships drew a pink grid over the picture. So Hyprnux ships its own copy of libcamera 0.7.2, `hyprnux-camera`, with fixes, in place of Arch's:

- A small picture, such as a video call or a browser preview, now uses every pixel of the sensor, not one in several. It is less noisy, and a flat wall no longer shows a grid, bands or columns.
- A picture of another shape than the sensor's is taken from the centre of the sensor, not from its left edge, and the exposure and colors are measured on that same area.
- libcamera now knows the OV08X40, so a new brightness setting reaches the right frame.

Apps made for Arch's libcamera, PipeWire's camera module first, work with this copy unchanged. Hyprnux keeps it until Arch's libcamera has the same fixes. When libcamera's next major version reaches Arch, Hyprnux moves the fixes to it.

### The camera light

On the laptops with the CVS bridge chip, the small light next to the camera can stay off while the camera films. The Linux driver of the bridge chip, `intel_cvs`, tells the chip that the computer drives the light, and no part of Linux then drives it. Intel's own driver tells the chip to drive the light itself. `hyprnux-camera-dkms` makes the same change, so the light should come on while the camera films and go off after.

To see when an app uses the camera, look at the bar: a green camera dot appears in the privacy indicator while an app takes the camera through PipeWire. An app that reads the camera device directly, without PipeWire, does not show there.

### Check it

On the OV08X40 behind the CVS:

```bash
systemctl --user is-active hyprnux-camera-stack-relay
journalctl --user -u hyprnux-camera-stack
wpctl status
```

The first command prints `active`. The second shows the camera service's messages. `wpctl status` lists **Hyprnux Camera** under Video, Sources, and no libcamera device.

On the other IPU6 laptops:

```bash
journalctl --user -b -o cat -u wireplumber | grep 'Using tuning file'
```

After the camera has been opened once, this prints the tuning file libcamera uses. `wpctl status` lists the camera under Video, Sources.

### Remove it

On the OV08X40 behind the CVS:

```bash
sudo pacman -R hyprnux-camera-stack hyprnux-camera-dkms hyprnux-camera-relay hyprnux-camera-tuning
```

If pacman says another package needs one of them, add that package to the line. This puts the kernel's own drivers back at the next start.

On the other IPU6 laptops:

```bash
sudo pacman -R hyprnux-camera-tuning
sudo pacman -S libcamera libcamera-ipa libcamera-tools
```

The second command puts Arch's camera library back in place of `hyprnux-camera`: answer yes when pacman offers to remove it.

On both, an edited settings file is kept with the `.pacsave` extension.

#### Remove libcamera

A laptop with the OV08X40 behind the CVS that used libcamera before keeps it after the camera stack is installed: nothing removes it by itself. Remove it with:

```bash
sudo pacman -R hyprnux-camera pipewire-libcamera
```

Then restart the computer, or log out and back in.
