---
title: Camera settings
description: "Set the camera by editing a file: where the three config.toml files are, which one wins, presets, per-sensor files, every setting with its default, examples, and what a mistake does."
audience: user
---

# Camera settings

You can set the camera by editing a file. The Camera page of the Settings app writes the same file, but you do not need it.

## Where the files are

| File | Who it is for |
|---|---|
| `~/.config/hyprnux/camera/config.toml` | you only |
| `/etc/hyprnux/camera/config.toml` | every user of this computer (edit it as root) |
| `/usr/share/hyprnux/camera/config.toml` | the values the package ships, each with a comment that explains it. Do not edit it: an update replaces it. Copy lines from it. |

**Which one wins.** For each setting, your file wins over the computer's file, which wins over the shipped file. Write only the settings you want to change. A setting you leave out comes from the file below.

Each file is in TOML: one setting per line, its name, `=`, and its value. A line that starts with `#` is a comment: write as many as you like.

```toml
# Lighter, and no flicker under 60 Hz lamps.
brightness = 1.25
flicker = "60"
```

Write the names as they are, without quotes, one per line. Do not put them under a `[section]` header and do not join two names with a dot: this file has no sections.

The folders may not exist yet. Create them: `mkdir -p ~/.config/hyprnux/camera`, or `sudo mkdir -p /etc/hyprnux/camera`.

## Presets

A preset is a named set of settings in a file of its own, `<name>.toml`, in a `presets` folder next to the `config.toml` files:

| Folder | Who it is for |
|---|---|
| `~/.config/hyprnux/camera/presets/` | you only |
| `/etc/hyprnux/camera/presets/` | every user of this computer (edit it as root) |
| `/usr/share/hyprnux/camera/presets/` | the presets the package ships. Do not edit them: an update replaces them. Copy one under another name. |

A preset's name is made of lowercase letters, digits, dots and dashes, up to 48 characters; `none` is not a name. A file of the same name in a higher folder replaces the lower one whole: the two are not mixed.

A preset file is written like `config.toml`. It may set any setting but `preset` and `min-size`, and it has three settings of its own, each optional: `label`, the name to show in English; `label-fr`, the name to show in French; `sensor`, the only sensor it applies on (such as `"ov08x40"`). Save this as `~/.config/hyprnux/camera/presets/office.toml`:

```toml
# My office look.
label = "Office"
label-fr = "Bureau"
contrast = 1.1
saturation = 1.15
gamma = 2.4
```

Then pick it in your `config.toml`. A line next to `preset` wins over the preset:

```toml
# The office look, with a little more color.
preset = "office"
saturation = 1.2
```

The camera then uses `contrast` 1.1 and `gamma` 2.4 from the preset, and `saturation` 1.2 from your line.

**Which one wins.** The preset's settings win over the files below the file that names it. The other lines of that file, and the files above it, win over the preset. `preset = "none"` in your file picks no preset, even when the computer's file names one.

**When a preset is missing.** If no folder holds the preset, or its file is broken, the camera says so and uses your settings without it. A preset made for another sensor is not applied either. A preset file that breaks while the camera runs keeps its last correct version.

The package ships five styles and one preset of a single setting:

- `natural` (Natural): the shipped color matrices (`matrix = 1`), contrast and color unchanged.
- `vivid` (Vivid): `natural` with more color (`saturation = 1.3`).
- `faithful` (Faithful): the published color matrices at full strength (`matrix = 2`).
- `contrasted` (Contrasted): `faithful` with deeper blacks and lighter whites (`contrast = 1.15`).
- `relief` (Relief): a strong look, with contrast 1.3, gamma 2.6, color 1.2, light sharpening and the shipped matrices. It also sets `flicker = "50"`: in a 60 Hz country, add `flicker = "60"` next to `preset`.
- `contrast-1.15`: the contrast of 1.15 only.

Each preset the package ships gives a picture of its own: a test refuses one whose settings are the shipped ones, or another preset's. To see what a preset does to a test scene, with no camera, render one with the tool (the folder given to `--out` must not exist):

```
$ hyprnux-camera-stack-tool isp-render --synthetic 1 --scene chart --size 720p --preset vivid --out ~/vivid-chart
```

`--settings FILE` does the same with a settings file. The render takes the look (`brightness`, `contrast`, `gamma`, `saturation`) and the color matrices (`matrix`), and names the settings it cannot show (`sharpness`, `denoise`, `flicker` and others).

## Per-sensor files

Some image data differs from one camera module to another: the color matrices, the white locus, the lens shading, and the sensor's measured black level and noise. It is in a file named after the sensor, `<sensor>.toml`, in a `sensors` folder next to the `config.toml` files:

| File | Who it is for |
|---|---|
| `~/.config/hyprnux/camera/sensors/ov08x40.toml` | you only |
| `/etc/hyprnux/camera/sensors/ov08x40.toml` | every user of this computer (edit it as root) |
| `/usr/share/hyprnux/camera/sensors/ov08x40.toml` | the values the package ships, each with a comment that explains it. Do not edit it: an update replaces it. Copy lines from it. |

Each setting wins alone: your file, then the computer's, then the shipped file. The shipped file lists every setting, those not measured yet as comments. Its color matrices are used at the strength of `matrix` (see "Image" below): with the default `0`, they change nothing. `ccm-2700 = []` removes one matrix. Your own file must stay under 4 KiB; a longer one is ignored.

For the OV08X40, Settings has a page for this: "Sensor calibration", an advanced page that shows while the camera in use has this sensor. It lists the values the camera uses (the color matrices and white locus by temperature, the lens shading, the black level and the sensor noise) and says, for each, whether the package supplies it, this computer's file sets it, or you set it. You change one value at a time, and each section's reset button takes its lines out of your file, so the camera goes back to the supplied values. The page writes your own file and keeps its other lines and comments. A list of numbers is typed on one line, separated by a comma and a space (`1, 0, 0, 0, 1, 0, 0, 0, 1`); a value the camera would ignore, or a file over the limit, is not saved.

## Defaults for one sensor

Some cameras look best with settings of their own. For such a sensor the package ships a file named after it, `<sensor>.toml`, in a `sensor-defaults` folder next to the shipped `config.toml`:

| File | Who it is for |
|---|---|
| `/usr/share/hyprnux/camera/sensor-defaults/ov02e10.toml` | the defaults the package ships for the OV02E10 camera. Do not edit it: an update replaces it. |
| `/usr/share/hyprnux/camera/sensor-defaults/unmeasured.toml` | the defaults of a sensor that has no file of its own and that the stack has not been measured on. Do not edit it: an update replaces it. |

It is a level of its own, between the shipped file and the computer's file. For each setting, your file wins over the computer's file, which wins over the sensor's defaults, which win over the shipped file. A setting the sensor's file leaves out comes from the shipped file. Only the shipped folder has this level: to change a setting for every camera of a computer, or for yourself, set it in your own file or the computer's, which win over it.

A sensor with no file here uses the shipped values, unless the stack has not been measured on it: the sensors it has been measured on are listed in `measured-sensors.toml`, next to `config.toml`. A sensor that is not in that list and has no file of its own reads `unmeasured.toml` as its level, with the same rank. That file sets `matrix = 1`: the sensor takes the generic color matrix at the shipped strength, where the shipped `0` would leave its colors alone. Nothing in it is fitted to a camera. The camera service says in its journal, once, that these values are in force. The package ships one file for a sensor today, for the OV02E10, besides the generic one. The OV02E10's values were tuned by eye, under one light, on one machine: they are to be reviewed after a measurement.

The file is written like `config.toml`. It may not set what is a choice of the moment and not a default: a manual pose (`exposure`, `exposure-us`, `gain`, `white-balance` and `kelvin`), `min-size` (only the relay reads it), and a `preset` other than `"none"`. A line that sets one is ignored, with a note, and the other lines stay. The camera reads the file when a stream starts and again with the shipped `config.toml`; it does not watch it on its own.

The tables below give the common defaults, those of the shipped file. `hyprnux-camera-stack-tool settings --sensor ov02e10` prints the settings of a camera with that sensor, with the file each value comes from. Without `--sensor`, `settings` takes the camera the camera service is serving, unless `--data-dir` or `--config-dir` names a folder. `--check` reads a file of a `sensor-defaults` folder as the camera does, and tells the lines it ignores. `hyprnux-camera-stack-tool sensor-file ov02e10 --defaults FILE` prints the lines of a file you tuned that differ from the common defaults, as the text of such a file, and names the lines it leaves out. `hyprnux-camera-stack-tool sensor-file --config FILE --kelvin K` reads a settings file instead and prints the color matrix its `matrix` and `mix-` lines give for the light of `K` kelvin, as the `ccm-fallback-kelvin` and `ccm-K` lines of a per-sensor file; `red-gain` and `blue-gain` come out as comments, and a named preset is not applied. `--config` without `--kelvin` is a usage mistake.

## The settings

Numbers are written as they are (`0.5`, `1`), on and off as `true` and `false`, and choices as text in double quotes (`"light"`). The `flicker` values are text too: `flicker = "50"`, with the quotes.

### Image

| Setting | Values | Default | What it does |
|---|---|---|---|
| `preset` | `"none"` or a preset's name | `"none"` | Picks a preset: see "Presets" above. |
| `brightness` | −2 to 2 | `0.75` | Lighter or darker, in EV: `1` doubles the light, `-1` halves it. `0` is the plain metered exposure; `0.75` is the shipped look. `exposure-bias` is another name for it; when a file sets both, `brightness` wins. |
| `contrast` | 0 to 2 | `1` | Above 1: deeper blacks and lighter whites. Below 1: flatter. |
| `gamma` | 0.1 to 10 | `2.2` | Above 2.2: lighter shadows and mid-tones. Black and white stay. |
| `saturation` | 0 to 4 | `1` | More or less color. `0` is black and white. |
| `vibrance` | −1 to 2 | `0` | Livens dull colors and spares vivid ones; below 0, dulls them. Greys stay grey. `0` changes nothing. With `"balanced"` only. |
| `matrix` | 0 to 2 | `0` | The strength of the sensor's color matrices: `0` none, `1` the shipped ones, `2` the published ones. A sensor with no matrices of its own takes a generic one at this strength. A sensor that has not been measured and has no defaults file of its own starts at `1`. |
| `hue` | −180 to 180 | `0` | Turns every color, in degrees; greys stay grey. |

**The generic matrix.** A sensor whose file holds no color matrices used to ignore `matrix`. It now takes a generic matrix, the same for every such sensor, at the strength of `matrix`. It comes from another module's published matrices (Armin Felder, libcamera patchwork 28297, CC0-1.0); it is not fitted to your camera. So a preset that doses the matrix (`natural`, `faithful`, `relief`) now changes the image on a sensor with no color data, where it changed nothing before. With `matrix = 0` nothing changes. A sensor that the stack has not been measured on and that has no defaults file of its own starts with `matrix = 1` (see "Defaults for one sensor" above), unless you set `matrix` yourself.

**Free color.** `red-gain` and `blue-gain` multiply the red and the blue the white balance gives, and keep the brightness of a grey. The six `mix-` settings mix the colors of the image: `mix-xy` is the share of the color `y` added to the color `x` (the first letter is the row, the second the column). The diagonal follows, so that each row still adds up to 1 and greys stay grey: `mix-rg = 0.1` adds a tenth of the green to the red and leaves nine tenths of the red's own. When every mix is `0`, there is no mix. The mixes apply after the sensor's matrix, and `hue` after the mixes.

### Processing

| Setting | Values | Default | What it does |
|---|---|---|---|
| `treatment` | `"light"`, `"balanced"` | `"balanced"` | `"light"`: the least power, with the light processing's stages on any NV12 stream up to 1080p (the economy profile, below); a stream above 1080p or in another format runs the full processing with every setting. `"balanced"`: less noise, still low power. The settings marked "With `"balanced"` only" change nothing with `"light"`, except on a stream above 1080p or in another format than NV12. A high gain raises `detail` with `"light"`, see below. |
| `detail` | `"auto"`, `"smooth"`, `"natural"`, `"sharp"` | `"auto"` | `"smooth"`: less noise, a little less fine detail. `"sharp"`: sharper edges, more noise. `"auto"`: `"natural"` with `"light"`, `"smooth"` with `"balanced"`. With `"light"` only: `"balanced"` has its own noise settings below. With `"light"`, a high gain raises your choice, never lowers it: from a gain of 4 `"sharp"` becomes `"natural"`, from a gain of 8 every choice becomes `"smooth"`. It comes back once the gain falls under 3.2 and 6.4, a few images later. |
| `temporal` | `true`, `false` | `true` | Reduces noise over time on still areas. A slow, faint movement can leave a light trail. |
| `temporal-strength` | 0.25 to 2 | `1` | How strongly `temporal` works: higher is smoother on still areas, with longer trails; lower follows movement sooner, with more noise. With `"balanced"` only. As the gain rises above 2, the camera raises it by up to half (never above 2) while `temporal` is on. |
| `denoise` | 0 to 2 | `1` | Noise reduction within each image. `0` is off. `true` is read as 1 and `false` as 0. With `"balanced"` only. As the gain rises above 2, the camera smooths more, up to the sensor's highest gain; at `1`, an image taken at a gain of 2 or less is the same as before. Above `1` it smooths more at every gain (its strength stops growing at `1.5`). |
| `sharpness` | 0 to 4 | `0` | Sharpens the edges; the faintest details, under the noise, are left alone. `0` is off. With `"balanced"` only. |
| `reduction` | `"auto"`, `"block4"`, `"footprint"`, `"demosaic-area"`, `"demosaic-cubic"` | `"auto"` | How a smaller image is made from the sensor's pixels. `"auto"` picks the best for each size; another value is used where the size allows it, else `"auto"`'s choice, with a note. With `"balanced"` only. |
| `site-pattern` | `true`, `false` | `true` | Corrects the sensor's fine 4×4 pattern. With `"balanced"` only; the economy profile always corrects it. |

### Light and exposure

| Setting | Values | Default | What it does |
|---|---|---|---|
| `flicker` | `"auto"`, `"50"`, `"60"`, `"off"` | `"auto"` | Stops the flicker of mains lamps. `"auto"` finds it; `"60"` for North America and other 60 Hz countries. |
| `slow-in-dark` | `true`, `false` | `true` | In low light, up to 1/15 s per image: less noise, but moving things blur more. |
| `exposure` | `"auto"`, `"lock"`, `"manual"` | `"auto"` | `"lock"` keeps the exposure of the moment. `"manual"` uses `exposure-us` and `gain`. |
| `exposure-us` | 1 to 1000000, a whole number | `10000` | The exposure time in microseconds, with `"manual"` only. |
| `gain` | 1 to 64 | `1` | The sensor gain, with `"manual"` only. |
| `digital-gain` | `"sensor"`, `"unity"`, `"2x"`, `"4x"` | `"sensor"` | The sensor's digital gain: `"sensor"` as the driver sets it, `"unity"` none (the analogue gain takes over), `"2x"` and `"4x"` twice and four times unity, cut to what the sensor allows (on the OV02E10, codes 512 and 1020). |
| `highlights` | 0.1 to 10, or `"off"` | `0.5` | How much of the image, in percent, may burn before the exposure goes down. `"off"` lets it burn. |
| `even-light` | `"off"`, `"mild"`, `"strong"` | `"mild"` | Bright and dark areas together. `"mild"` lowers the exposure a little when the highlights burn and lifts the shadows; `"strong"` also keeps the whites from burning. |
| `white-balance` | `"auto"`, `"lock"`, `"manual"` | `"auto"` | `"lock"` keeps the white of the moment. `"manual"` uses `kelvin`. |
| `kelvin` | 2800 to 6500, a whole number | `5000` | The light's color with `"manual"`: low is warm light, high is daylight. On a camera without a color calibration, `"manual"` starts from the white the camera estimated and moves it by a generic slope: the color is close, not exact. |
| `temperature` | −1 to 1 | `0` | Cooler (below 0) or warmer (above 0) than the white balance. |
| `tint` | −1 to 1 | `0` | Greener (below 0) or more magenta (above 0). |
| `red-gain` | 0.5 to 2 | `1` | More or less red than the white balance gives. `1` changes nothing. |
| `blue-gain` | 0.5 to 2 | `1` | More or less blue than the white balance gives. `1` changes nothing. |
| `mix-rg` | −0.5 to 0.5 | `0` | The share of green added to the red of the image. `0` changes nothing. |
| `mix-rb` | −0.5 to 0.5 | `0` | The share of blue added to the red of the image. |
| `mix-gr` | −0.5 to 0.5 | `0` | The share of red added to the green of the image. |
| `mix-gb` | −0.5 to 0.5 | `0` | The share of blue added to the green of the image. |
| `mix-br` | −0.5 to 0.5 | `0` | The share of red added to the blue of the image. |
| `mix-bg` | −0.5 to 0.5 | `0` | The share of green added to the blue of the image. |
| `awb-clip` | `true`, `false` | `true` | The white balance leaves the burnt areas out. |

### Sizes

| Setting | Values | Default | What it does |
|---|---|---|---|
| `min-size` | `"off"`, or a size in quotes from `"320x240"` to `"1920x1080"` | `"1280x720"` | The smallest image size offered to applications. With `"1280x720"`, a browser no longer takes 640x480. `"off"` offers every size. A preset cannot set it. |

**Sizes and rates offered.** An application that asks for no size gets the smallest size offered of at least 1280x720: 1280x720, or 1920x1080 with `min-size = "1920x1080"`. A camera whose every size is under `min-size` offers them all. An application that fixes a whole number of images per second (28 for the OV08X40's 200/7, as a browser does) receives the sensor's real cadence, and each image's timestamp carries it.

**Sizes in the preview.** The preview lists the sizes the camera offers to applications, so `min-size` cuts its list too. With the default `"1280x720"` the OV08X40 offers 6 of its 12 sizes: 3852x2176, 3840x2160, 1920x1080, 1440x1080, 1280x960 and 1280x720. The six smaller ones (1024x768, 960x540, 854x480, 640x480, 640x360 and 320x240) show with `min-size = "off"` or a lower minimum. The preview opens at 1920x1080 (at the held size when another application holds the camera) and draws a size in native pixels when it fits the screen. The full image, 3852x2176, is wider than a 3840-pixel screen: the window says it is reduced (by about 0.3 % on a 3840x2400 screen), and **Native pixels** shows it whole, with scroll bars. While another application holds the camera at a size, that is the only size the preview can stream.

**When a change applies.** A saved change reaches the running camera within a few images, without starting it again: in `config.toml`, in a preset and in a per-sensor file alike. Most settings act on the next image. `treatment`, `detail`, `temporal` and `reduction`, and in a per-sensor file `black-level` and the `noise-` and `quad-` values, change how the picture is built: the camera builds the new processing beside the running one and switches between two images, with one line in the journal; if the build fails, the running one stays. `min-size` changes the sizes the camera offers: at once when no application uses the camera, otherwise as soon as the last one closes it, never during a stream.

**The light processing.** With `treatment = "light"`, the camera runs its lightest processing, for 1280x720 and 1920x1080 images; any other NV12 stream (another size, another sensor, or a per-sensor `black-level` other than 64) runs the economy profile, with a note: the full processing with the light processing's stages, that is the noise reduction over time (`temporal`, at its plain strength), no smoothing and no sharpening unless `detail` asks for one (`"smooth"` or `"sharp"`), no vibrance, the automatic `reduction`, and the sensor's pattern always corrected. Above 1080p (the sensor's full image, 3852x2176, and its reduction to 3840x2160), and for a stream in another format than NV12, `"balanced"` always runs, with every setting. The light processing and the economy profile apply every setting but those marked "With `"balanced"` only", and `detail` picks their one smoothing or sharpening step. When the gain rises, they raise that step (see `detail`): the picture of a dim room is smoother, a little less sharp. `"balanced"` smooths more by itself as the gain rises (see `denoise` and `temporal-strength`). The Camera page also shows, with `"light"`, the settings marked "With `"balanced"` only", since it does not know the stream, and shows `detail` with `"light"` only.

**Manual exposure.** The sensor has limits. The longest `exposure-us` is about 66 ms, the time of one image at 15 per second, and a longer time is outside the limits. If `exposure-us` or `gain` is outside them, the camera uses the exposure of the file below, finally `"auto"`, and says so (see "Mistakes" below).

The file may also hold settings of the other camera stack of Hyprnux, such as `look`. This camera ignores them.

## Examples

**The whole computer a little brighter.** Run `sudoedit /etc/hyprnux/camera/config.toml` and write:

```toml
# Half a stop over the shipped 0.75, for every user.
brightness = 1.25
```

Every user gets a picture half a stop lighter than the shipped look, unless their own file sets `brightness`.

**One user picks the economy processing.** In `~/.config/hyprnux/camera/config.toml`:

```toml
# The least power: the light processing.
treatment = "light"
```

**Lamps flicker in a 60 Hz country.** For the whole computer, in `/etc/hyprnux/camera/config.toml`:

```toml
# Mains at 60 Hz here: the quotes are needed.
flicker = "60"
```

## See what is in effect

The `settings` command prints every setting with its value as you would write it and the file it comes from. Here the computer's file sets `brightness` and `flicker`, and the user's file sets `treatment` and `saturation`:

```text
$ hyprnux-camera-stack-tool settings
key                value       from
preset             "none"      built in
treatment          "light"     ~/.config/hyprnux/camera/config.toml
detail             "auto"      /usr/share/hyprnux/camera/config.toml (natural, from treatment light)
temporal           true        /usr/share/hyprnux/camera/config.toml
temporal-strength  1           /usr/share/hyprnux/camera/config.toml
denoise            1           /usr/share/hyprnux/camera/config.toml
sharpness          0           /usr/share/hyprnux/camera/config.toml
reduction          "auto"      /usr/share/hyprnux/camera/config.toml
brightness         1.25        /etc/hyprnux/camera/config.toml
contrast           1           /usr/share/hyprnux/camera/config.toml
gamma              2.2         /usr/share/hyprnux/camera/config.toml
saturation         1.2         ~/.config/hyprnux/camera/config.toml
vibrance           0           /usr/share/hyprnux/camera/config.toml
matrix             0           built in
hue                0           /usr/share/hyprnux/camera/config.toml
highlights         0.5         /usr/share/hyprnux/camera/config.toml
even-light         "mild"      /usr/share/hyprnux/camera/config.toml
site-pattern       true        /usr/share/hyprnux/camera/config.toml
exposure           "auto"      /usr/share/hyprnux/camera/config.toml
exposure-us        10000       /usr/share/hyprnux/camera/config.toml (read with manual only)
gain               1           /usr/share/hyprnux/camera/config.toml (read with manual only)
digital-gain       "sensor"    /usr/share/hyprnux/camera/config.toml
white-balance      "auto"      /usr/share/hyprnux/camera/config.toml
kelvin             5000        /usr/share/hyprnux/camera/config.toml (read with manual only)
temperature        0           /usr/share/hyprnux/camera/config.toml
tint               0           /usr/share/hyprnux/camera/config.toml
red-gain           1           /usr/share/hyprnux/camera/config.toml
blue-gain          1           /usr/share/hyprnux/camera/config.toml
mix-rg             0           /usr/share/hyprnux/camera/config.toml
mix-rb             0           /usr/share/hyprnux/camera/config.toml
mix-gr             0           /usr/share/hyprnux/camera/config.toml
mix-gb             0           /usr/share/hyprnux/camera/config.toml
mix-br             0           /usr/share/hyprnux/camera/config.toml
mix-bg             0           /usr/share/hyprnux/camera/config.toml
awb-clip           true        /usr/share/hyprnux/camera/config.toml
flicker            "60"        /etc/hyprnux/camera/config.toml
slow-in-dark       true        /usr/share/hyprnux/camera/config.toml
min-size           "1280x720"  /usr/share/hyprnux/camera/config.toml

ignored:
  ~/.config/hyprnux/camera/config.toml:4: unknown key "contrst", ignored
used by the libcamera stack only:
  ~/.config/hyprnux/camera/config.toml:5: "look"

A change reaches a running camera within a few images; min-size waits until no application uses the camera.
```

The lines under `ignored:` are the lines of your files that the camera does not use, with their line number and the reason. The lines under `used by the libcamera stack only:` are settings of the other camera stack: they are expected in a shared file. The command adds `--json` for a script.

To check one file before you rely on it, give it to `--check`. It prints one line per setting, with its line number. A file in a `presets` folder is checked as a preset, where `label`, `label-fr` and `sensor` are good settings:

```text
$ hyprnux-camera-stack-tool settings --check ~/.config/hyprnux/camera/config.toml
2  treatment      ok
3  brightness     ignored: 3 is not a number from -2 to 2
4  contrst        ignored: unknown key
5  flicker        ignored: 60 is not "auto", "50", "60" or "off" (a number, where text in quotes is expected)
```

A file that is not valid TOML gives one line and no setting:

```text
$ hyprnux-camera-stack-tool settings --check ~/.config/hyprnux/camera/config.toml
~/.config/hyprnux/camera/config.toml: not valid TOML at line 2, column 13: string values must be quoted, expected literal string; the file is ignored, its last good version stays
```

A `.toml` file in a `sensors` folder is checked as a per-sensor file. A good one gives one line; a mistake gives its line number and the reason:

```text
$ hyprnux-camera-stack-tool settings --check /usr/share/hyprnux/camera/sensors/ov08x40.toml
/usr/share/hyprnux/camera/sensors/ov08x40.toml: every key is good (a per-sensor file)
```

Neither command starts the camera. `--check` ends with status 0 when every setting is good, 1 when one was ignored, 65 when the file is not valid TOML, and 66 when it cannot be read.

## Mistakes

A mistake never stops the camera.

- **A misspelled name** (`contrst = 1`): that line is ignored. The rest of the file works.
- **A wrong value** (`brightness = 3`, `temporal = "yes"`, `flicker = 60` without the quotes): that setting is ignored in this file, and the value from the file below is used.
- **An old on/off form** (`sharpness = true`): read as `1`, and `false` as `0`, with a note that asks for a number. `denoise = true` and `denoise = false` are read as `1` and `0` without a note.
- **A section or a dotted name** (`[camera]`, `look.style = "p1"`): ignored, with the settings under the section. Write the names alone.
- **A broken file**: text without quotes (`treatment = light`), a missing quote, a name written twice, a half-saved file. The whole file is ignored, and the message gives the line and the column. If the camera is running, it keeps the last correct version of that file until you fix it.

Each mistake is written once in the journal, with the file and the line: `journalctl --user -u hyprnux-camera-stack-relay` for your own file, `journalctl -u hyprnux-camera-stack` for the computer's files. The `settings` command above shows the same.
