#!/usr/bin/env bash
# Checks 50-hyprnux-camera.conf, the WirePlumber rules of this package:
# its two sections and their rules are there (the libcamera route's front
# camera priority and infrared device rule in monitor.libcamera.rules, the
# IPU6 rule of both routes in monitor.v4l2.rules), the infrared rule has
# two match objects (device.api "libcamera" with device.product.name, or
# with device.description, both "hm1092"), no other priority is
# set, only the IPU6 nodes and the infrared device are disabled (whole
# devices, no node), brackets and braces balance, no line names one
# machine, and, when PipeWire's spa-json-dump is installed, that it parses
# the file as SPA JSON.
# Reads the file, writes nothing, connects to no PipeWire or WirePlumber.
#
#   tests/test-wireplumber-conf.sh [FILE]
#
# FILE defaults to ../50-hyprnux-camera.conf. A file of
# wireplumber.conf.d that does not parse can stop WirePlumber at start
# (no sound, no camera): the package must never ship one.
# Without spa-json-dump (package pipewire), the structure checks still run
# and the test says the parse was skipped. HYPRNUX_SPA_JSON_DUMP names
# another parser (a path that does not exist forces the skip).
set -euo pipefail
export LC_ALL=C

[[ $# -le 1 ]] || { echo "usage: $0 [FILE]" >&2; exit 2; }
file=${1:-$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/../50-hyprnux-camera.conf}
name=50-hyprnux-camera.conf
[[ -r $file ]] || { echo "$name: cannot read $file" >&2; exit 1; }

bad=0
fail() { echo "$name: $*" >&2; bad=$((bad + 1)); }

# The file without comments: SPA JSON comments start with # outside a
# string; this file has no # inside a string.
body=$(sed -e 's/#.*$//' -- "$file")

# Each section once, at the start of a line.
for section in monitor.libcamera.rules monitor.v4l2.rules; do
    n=$(grep -c -E "^${section//./\\.} = \\[" <<<"$body" || true)
    [[ $n -eq 1 ]] || fail "section $section found $n times, expected 1"
done

# The settings each rule must hold, each a whole line once (blanks at
# both ends left out). On the libcamera route the colour camera gets
# 1100 and the libcamera device of the infrared sensor (model hm1092) is
# disabled; on both routes the IPU6 nodes are disabled.
lines=$(sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' <<<"$body")
for want in \
    'node.name = "~^libcamera_input"' \
    'api.libcamera.location = "front"' \
    'priority.session = 1100' \
    'device.product.name = "hm1092"' \
    'device.description = "hm1092"' \
    'device.product.name = "ipu6"'; do
    n=$(grep -c -x -F -- "$want" <<<"$lines" || true)
    [[ $n -eq 1 ]] || fail "\"$want\" found $n times, expected 1"
done
# The infrared rule has two match objects, each with device.api, so the
# line appears twice.
n=$(grep -c -x -F -- 'device.api = "libcamera"' <<<"$lines" || true)
[[ $n -eq 2 ]] || fail "\"device.api = \"libcamera\"\" found $n times, expected 2"
n=$(grep -c -x -F -- 'device.disabled = true' <<<"$lines" || true)
[[ $n -eq 2 ]] || fail "\"device.disabled = true\" found $n times, expected 2"

# The two match objects of the infrared rule, in this order, as one run of
# lines: WirePlumber takes the objects of matches as an OR, so the rule
# fires on the product name or on the description.
n=$(awk '
    { l[NR] = $0 }
    END {
        split("{|device.api = \"libcamera\"|device.product.name = \"hm1092\"|}|{|device.api = \"libcamera\"|device.description = \"hm1092\"|}", want, "|")
        for (i = 1; i + 7 <= NR; i++) {
            ok = 1
            for (j = 1; j <= 8; j++) if (l[i + j - 1] != want[j]) { ok = 0; break }
            if (ok) found++
        }
        print found + 0
    }' <<<"$lines")
[[ $n -eq 1 ]] || fail "the two match objects of the hm1092 rule (api and name, api and description) found $n times, expected 1"

# No other priority: the stack's node ranks itself (priority.session 2000).
while IFS= read -r line; do
    fail "sets another priority: $line"
done < <(grep -n -E 'priority\.' <<<"$body" | grep -v -E '^[0-9]+:[[:space:]]*priority\.session = 1100[[:space:]]*$' || true)

# The libcamera rules belong to monitor.libcamera.rules (the libcamera
# monitor reads them there), and the IPU6 rule to monitor.v4l2.rules: the
# hm1092 and front-camera lines sit between the two section heads, the
# ipu6 line after the V4L2 one, or they match nothing.
first() { grep -n -m 1 "$@" <<<"$lines" | cut -d: -f1 || true; }
libcam=$(first -E '^monitor\.libcamera\.rules = \[')
front=$(first -x -F 'api.libcamera.location = "front"')
infrared=$(first -x -F 'device.product.name = "hm1092"')
infrared_description=$(first -x -F 'device.description = "hm1092"')
v4l2=$(first -E '^monitor\.v4l2\.rules = \[')
ipu6=$(first -x -F 'device.product.name = "ipu6"')
if [[ -n $libcam && -n $infrared && -n $v4l2 ]] &&
    ! (( libcam < infrared && infrared < v4l2 )); then
    fail "the hm1092 rule must sit in monitor.libcamera.rules"
fi
if [[ -n $libcam && -n $infrared_description && -n $v4l2 ]] &&
    ! (( libcam < infrared_description && infrared_description < v4l2 )); then
    fail "the hm1092 description match must sit in monitor.libcamera.rules"
fi
if [[ -n $libcam && -n $front && -n $v4l2 ]] &&
    ! (( libcam < front && front < v4l2 )); then
    fail "the front camera rule must sit in monitor.libcamera.rules"
fi
if [[ -n $v4l2 && -n $ipu6 ]] && ! (( v4l2 < ipu6 )); then
    fail "the ipu6 rule must sit in monitor.v4l2.rules"
fi

# No node is disabled: only whole devices (IPU6 nodes, infrared sensor).
while IFS= read -r line; do
    fail "disables a node: $line"
done < <(grep -n -E 'node\.disabled' <<<"$body" || true)

# Generic rules only: no path, bus or name of one machine, and no product
# name but the IPU6 card and the infrared sensor model.
while IFS= read -r line; do
    fail "names one machine: $line"
done < <(grep -n -E '/dev/|/sys/|_SB_|pci-|object\.path|device\.name|device\.bus-path|device\.sysfs\.path|api\.libcamera\.path|api\.v4l2\.path|device\.product\.id|device\.vendor\.|device\.serial' <<<"$body" || true)
while IFS= read -r line; do
    fail "product name other than the IPU6 card or hm1092: $line"
done < <(grep -n -F 'device.product.name' <<<"$body" | grep -v -E '^[0-9]+:[[:space:]]*device\.product\.name = "(ipu6|hm1092)"[[:space:]]*$' || true)
while IFS= read -r line; do
    fail "description other than hm1092: $line"
done < <(grep -n -F 'device.description' <<<"$body" | grep -v -E '^[0-9]+:[[:space:]]*device\.description = "hm1092"[[:space:]]*$' || true)

# monitor.v4l2.rules runs on what PipeWire's udev enumerator gives, before
# the device is opened: api.v4l2.cap.* do not exist yet, so a match on
# them never matches (spa/plugins/v4l2/v4l2-udev.c, v4l2-device.c).
while IFS= read -r line; do
    fail "matches a property set after the rules run: $line"
done < <(grep -n -E 'api\.v4l2\.cap\.' <<<"$body" || true)

# Brackets and braces balanced, never closed before they open, strings
# closed (quoted strings removed first).
if ! sed -e 's/"[^"]*"//g' <<<"$body" | awk '
    /"/ { printf "unclosed string at line %d\n", NR; err = 1 }
    {
        for (i = 1; i <= length($0); i++) {
            c = substr($0, i, 1)
            if (c == "[") sq++
            else if (c == "]") sq--
            else if (c == "{") br++
            else if (c == "}") br--
            if (sq < 0 || br < 0) { printf "close before open at line %d\n", NR; err = 1; exit 1 }
        }
    }
    END {
        if (sq != 0) { printf "%d [ not closed\n", sq; err = 1 }
        if (br != 0) { printf "%d { not closed\n", br; err = 1 }
        exit err
    }' >&2; then
    fail "brackets, braces or strings do not balance"
fi

# The parse by PipeWire's own SPA JSON reader.
tool=${HYPRNUX_SPA_JSON_DUMP:-spa-json-dump}
if command -v -- "$tool" >/dev/null 2>&1; then
    if "$tool" "$file" >/dev/null 2>&1; then
        parse=ok
    else
        parse=failed
        fail "$tool refuses the file"
    fi
else
    parse="skipped ($tool not found)"
fi

echo "$name: $bad errors, spa-json-dump $parse"
(( bad == 0 ))
