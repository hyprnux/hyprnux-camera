# hyprnux-camera

The camera of Hyprnux: the camera daemon with GPU image processing and its PipeWire relay, the patched libcamera, the DKMS drivers for the Intel IPU6 sensors, the camera defaults, and Gaze, the face authentication. This repository holds code and documentation only. The recipes that build its packages live in https://github.com/hyprnux/hyprnux-packages.

## What it holds

| Folder | What is in it |
|---|---|
| `hyprnux-camera-stack/` | The camera daemon with GPU image processing, the tools and the PipeWire relay, as one Cargo workspace. |
| `hyprnux-camera/` | The `hyprnux-camera` package: libcamera with the Hyprnux GPU software ISP fixes and its signed IPA modules. |
| `hyprnux-camera-dkms/` | The camera drivers fixed for Linux 7.3 (DKMS), one folder per driver. |
| `hyprnux-camera-ir-dkms/` | The infrared camera driver (DKMS), one folder per driver. |
| `hyprnux-camera-relay/` | The virtual camera fed from PipeWire on demand, for Discord and Electron apps. |
| `hyprnux-camera-tuning/` | The camera defaults for the Intel IPU6: WirePlumber rules, libcamera tuning and software ISP settings. |
| `hyprnux-gaze/` | Gaze: the face authentication daemon, command and PAM module, infrared only. |
| `hyprnux-gaze-profile-ipu6-hm1092/` | The Gaze settings for the Intel IPU6 with the hm1092 infrared camera. |
| `docs/` | The camera documentation: `camera.md` and `camera.fr.md`. |

## Licenses

| What | License | License text |
|---|---|---|
| The camera stack and Gaze code | GPL-3.0-or-later | `LICENSE-GPL-3.0` |
| The kernel drivers | GPL-2.0-only | `LICENSE-GPL-2.0-only` |
| The tuning files, the relay files, the profile | CC0-1.0 | `LICENSE-CC0-1.0` |
| The packaging files and the library crates | MIT | `LICENSE-MIT` |
| The library crates | Apache-2.0 | `LICENSE-APACHE` |
| The preview launcher | BSD-2-Clause | `LICENSE-BSD-2-Clause` |
| The documentation in `docs/` | CC-BY-SA-4.0 | `LICENSE-CC-BY-SA-4.0` |
| The libcamera patches | The licenses of libcamera, listed in the recipe of `hyprnux-camera` | Those of libcamera, not in this repository |

`hyprnux-gaze/` also declares `LicenseRef-InsightFace-commercial` for the face models it uses; they are not in this repository. The package `hyprnux-camera-relay` also ships v4l2-relayd (GPL-2.0-only), which its recipe downloads; it is not in this repository either. Each folder names its own license in the recipe of its package. Some folders keep their own license files with their crates.

## Build and test

The packages built from this code install with pacman from the Hyprnux repository, once it is added (next section). They are built from the recipes of [hyprnux/hyprnux-packages](https://github.com/hyprnux/hyprnux-packages), which expect the code of each folder beside the recipe.

## Add the Hyprnux repository

Hyprnux has its own pacman repository, named `hyprnux-testing`. It is signed, so pacman can check every package. You add it once per machine, in three steps:

1. **Show the key and check the fingerprint.** Get the repository key and look at it:

   ```bash
   curl -fsSLO https://www.hyprnux.org/hyprnux.gpg
   gpg --show-keys hyprnux.gpg
   ```

   `pub` is the first line of the key's description; the line under it must read:

   ```text
   BF3FA18AE63F226028A83A2E3DA59F85B9821E2C
   ```

   That line is the key's fingerprint, its identifier. If yours is different, stop.

2. **Trust the key.** Tell pacman to trust it:

   ```bash wrap
   sudo pacman-key --add hyprnux.gpg
   sudo pacman-key --lsign-key BF3FA18AE63F226028A83A2E3DA59F85B9821E2C
   ```

3. **Add the repository to `pacman.conf`.** Add this to `/etc/pacman.conf`, above the line `[core]`. Hyprnux's own packages are found first, because pacman takes a package from the first repository that has it.

   ```ini
   [hyprnux-testing]
   SigLevel = Required DatabaseRequired
   Server = https://repo.hyprnux.org/$repo/os/$arch
   ```
