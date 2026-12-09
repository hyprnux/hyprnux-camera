---
title: Gaze package
description: What the hyprnux-gaze package installs, how its face authentication is turned on, and where gazed reads its settings.
audience: contributor
---

# hyprnux-gaze

Face authentication for Hyprnux, with the infrared camera only. The package
builds three programs of [Gaze](https://github.com/GunduLabs/gaze) from source at
a pinned commit, with the Hyprnux patches:

- `gazed`, the daemon;
- `gaze`, the command;
- `pam_gaze.so`, the PAM module.

It also ships the weights `gazed` loads.

It does not build the Gaze window (`gaze-gui`) or `pam_gaze_grosshack`. It ships
none of upstream's install scripts, which edit PAM stacks.

## What it installs

| Path | What |
|---|---|
| `/usr/bin/gazed`, `/usr/bin/gaze` | daemon and command |
| `/usr/lib/security/pam_gaze.so` | PAM module; no stack names it but hyprnux-login's own |
| `/etc/gaze/config.toml` | IR only (`rgb = ""`), liveness on with the IR anti-spoof model, templates encrypted |
| `/usr/lib/systemd/system/gazed.service` | hardened unit, see below |
| `/usr/lib/systemd/system-preset/80-hyprnux-gaze.preset` | keeps the unit disabled |
| `/usr/share/polkit-1/rules.d/50-hyprnux-gaze.rules` | one's own faces: one's own password |
| `/usr/share/gaze/models/` | five weights, root's, read-only, sums pinned in `gazed` |

The unit has no IP socket at all (`RestrictAddressFamilies=AF_UNIX AF_NETLINK`,
`IPAddressDeny=any`). It can open only V4L2 nodes, media controllers and `/dev/tpmrm0`
(`DevicePolicy=closed`): an IPU6 IR sensor is read directly over V4L2, after its
media link is set up, since GStreamer's `v4l2src` cannot read its 10-bit frames. Home folders are hidden and `/run/user` is read-only, which
keeps PipeWire camera sockets reachable. The system bus is pinned to its socket.

When another program streams the IR node, a face request waits up to 2.5 s for it with the
emitter off, then fails with "Infrared camera busy" and PAM falls back to the password. At
start, `gazed` sets the emitter off, unless another program streams the node.

`gazed` is built without model downloads. It loads a weight only from
`/usr/share/gaze/models`, owned by root, and only with the sha256 pinned in its
code. Any other file is refused. `package()` checks the same sums.

Without a TPM, templates stay encrypted under a root-only key file
(`host_key_fallback`). `gazed` then reports `StorageProtection = "host-key"`.

## Turning it on

1. Set `cameras.ir` in `/etc/gaze/config.toml` to the IR capture node.
2. Run `systemctl enable --now gazed.service`.
3. Run `gaze add-face default` as the user to enrol their face. polkit asks for that user's
   own password. Another account's faces still need an administrator.

## Configuration

Restart `gazed` after editing a file: `systemctl restart gazed.service`.

### Where a key comes from

A key takes the first of these that sets it, strongest first:

| Order | File | Who writes it |
|---|---|---|
| 1 | `/etc/gaze/config.d/*.toml`, in lexical order, the last file winning | Whoever adds a drop-in. A profile package ships one, such as `50-ipu6-hm1092.toml` from `hyprnux-gaze-profile-ipu6-hm1092` |
| 2 | `/etc/gaze/config.toml` | The package (Hyprnux's values, below), you, `gaze config set`, and `gazed` itself in one case |
| 3 | The default of the key | Built into `gazed` |

- **Drop-ins** merge key by key over `config.toml`. Only files whose name ends in `.toml` are read. One counts when it is a regular file (not a link) owned by root that group and others cannot write, and a valid Gaze config on its own; any other `.toml` file is skipped with a warning in the journal. When the folder itself is not owned by root, or group or others can write it, every drop-in is ignored.
- **`config.toml`** is a package file with `backup=`: your edits stay, and a newer version of the package's file arrives as `config.toml.pacnew`. Without the file, every key has its default. A file that is not valid TOML, or holds a value of the wrong type, makes loading the settings fail.
- **`gaze config get <key>`** shows a setting as merged from every file. **`gaze config set <key> <value>`** goes through polkit and writes `config.toml` only, keeping its comments. A value equal to the one a drop-in sets is not copied into `config.toml`. A different value is written, but the drop-in still wins, and the journal says so.
- **File-only keys** cannot be changed with `gaze config set`: the keys listed under "File-only keys" below and every key of `[duress]`.
- **`gazed` writes `config.toml` by itself** in one case. At start, when `encrypt_templates` is on, the template store was just upgraded, the machine has no TPM, `host_key_fallback` is off and no template is encrypted, it records `encrypt_templates = false`. It leaves a `config.toml` that is a link alone.
- **A key Gaze does not know** has no effect, and the journal warns that it is probably a typo. An invalid value makes `gazed` warn and fall back: safe values for `[security]`, the default face-size ratio for `[enrollment]`, the default liveness settings for `[liveness]`, the default for the invalid camera setting, and for `[duress]` the default `closed_threshold` and a `hold_ms` capped at 5000. `[inference]` is the exception: its values are checked when the models load.

### The keys

#### Hyprnux's values

The package's `/etc/gaze/config.toml` sets these keys. Every other key keeps its default.

| Section | Keys and values |
|---|---|
| `[inference]` | `execution_provider = "cpu"`, `device = "cpu"` |
| `[security]` | `level = "medium"` |
| `[cameras]` | `rgb = ""` (the RGB camera never authenticates), `ir = ""` (no IR camera, so face authentication stays off), `emitter_enabled = false`, `dark_luma_threshold = 20`, `parallel_capture = "never"`, `auto_rotate = true` |
| `[auth]` | `abort_if_ssh = true`, `abort_if_lid_closed = true`, `abort_before_first_resume = false`, `require_confirmation_lock_screen = false`, `require_confirmation_elevation = false`, `resume_grace_ms = 0`, `start_delay_ms = 0`, `start_delay_scope = "screen_lock"` |
| `[liveness]` | `enabled = true`, `threshold = 0.8`, `max_seconds = 2.0`, `ir_model = true`, `ir_threshold = 0.5` |
| `[storage]` | `encrypt_templates = true`, `host_key_fallback = true`, `unlock_gnome_keyring = false`, `unlock_kwallet = false` |
| `[duress]` | `enabled = false` |

`level = "medium"` loads `det_500m.onnx` and `w600k_mbf.onnx`, the InsightFace weights the package ships. `high` and `maximum` need weights it does not ship.

When templates are kept under the host key instead of a TPM, `gazed` turns `unlock_gnome_keyring` and `unlock_kwallet` off for that run.

#### File-only keys

| Key | Value | Default |
|---|---|---|
| `cameras.ir_emitter_device` | the V4L2 sub-device whose control switches the IR emitter: `name:<entity>`, a `/dev/v4l/` link or a node path | unset |
| `cameras.ir_emitter_control` | that control, by kernel or `v4l2-ctl` name; needs `ir_emitter_device` | `illuminator_1` |
| `cameras.ir_rotation` | `0` or `180` | `0` |
| `cameras.ir_mirror` | mirror the IR frames left to right, after `ir_rotation` | `false` |
| `cameras.ir_sensor_controls` | `"name=value"` controls held on `ir_emitter_device` during each IR capture; needs `ir_emitter_device` | empty |
| `cameras.ir_source_marker`, `cameras.ir_source_driver` | the root-owned marker and driver of a camera relay | unset |
| `cameras.allow_nonphysical_rgb`, `cameras.allow_untrusted_rgb_writers` | `allow_untrusted_rgb_writers` needs `allow_nonphysical_rgb` | |
| `liveness.ir_model`, `liveness.ir_threshold` | the IR anti-spoof model and its threshold | |
| `storage.host_key_fallback` | without a TPM, keep templates encrypted under a root-only key file | |
| every key of `[duress]` | `hold_ms` defaults to 600 and is capped at 5000; `closed_threshold` is at most 0.99 | |

Other limits the code checks: `cameras.rgb` defaults to `primary`, and `cameras.ir_frame_width` and `cameras.ir_frame_height` are at most 4096.

### Add a drop-in

To change one setting of this machine without touching the package's file, add a root-owned file in `/etc/gaze/config.d/`. This one names an IR camera and its emitter:

```toml
[cameras]
ir = "name:Intel IPU6 ISYS Capture 8"
emitter_enabled = true
ir_emitter_device = "name:hm1092"
ir_emitter_control = "illuminator_1"
```

1. Save it as `/etc/gaze/config.d/60-camera.toml`, owned by root with mode `0644`.
2. Run `systemctl restart gazed.service`.
3. Run `gaze config get cameras.ir` to see the merged value.

## PAM

The package changes no PAM stack. `pam-guard.sh <root>` fails if `pam_gaze*`
or `pam_u2f*` can run in `sudo`, `polkit-1`, `su`, `login` or `system-auth`. It
follows `include`, `substack` and `@include`, in `/etc/pam.d` and
`/usr/lib/pam.d`. `package()` runs it on the package, and the tests run it on
the installed system.

## Updating Gaze

1. Move `_commit` and set `pkgver` from `git describe`.
2. Rebase the patches.
3. Take the model sums from `crates/gazed/src/models.rs`.

## Tests

`tests/run-tests.sh [--out DIR]` runs everything in a throwaway Arch container:

1. It builds the package as a non-root user. `check()` runs Gaze's tests,
   except those that need the system bus or a TPM.
2. It installs the package.
3. It checks the files and the libraries, and that the unit stays disabled, and that
   `check()` passed the busy IR node tests.
4. It checks the rule with polkitd: it compiles, outside a session one's own
   faces keep the admin check, and in one they ask one's own password.
5. It runs the PAM guard on the system and on seven altered copies.
