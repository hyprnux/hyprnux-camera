#!/usr/bin/env bash
# Checks that a software-isp.conf holds known keys and values only, in the
# "key = value" form that hyprnux-camera's libcamera reads (patches 0009 and
# 0011), and that it holds the shipped size floor. Reads the file, writes
# nothing.
#
#   tests/test-software-isp-conf.sh [FILE]
#
# FILE defaults to ../software-isp.conf. A bad line would not stop the
# camera, but libcamera would ignore it and fall back to its default, with
# a warning at each start of the camera: the package must never ship one.
# The checker first runs on built-in witness lines: good ones must pass,
# broken ones must fail, so a checker that accepts everything fails too.
set -euo pipefail
export LC_ALL=C

# The min-size value the package ships: exactly one active line with it.
expect_min_size=1280x720

[[ $# -le 1 ]] || { echo "usage: $0 [FILE]" >&2; exit 2; }
file=${1:-$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/../software-isp.conf}
[[ -r $file ]] || { echo "software-isp.conf: cannot read $file" >&2; exit 1; }

re='^(reduction = (even-nearest|even-floor|even-ceil|footprint)|denoise = (off|on)|temporal = (off|t1|t2|t3))[[:space:]]*$'
# min-size: off, or WxH with each side from 1 to 16384, digits only, no
# leading zero (libcamera accepts leading zeros; the package never ships one).
re_size='^min-size = (off|([1-9][0-9]{0,4})x([1-9][0-9]{0,4}))[[:space:]]*$'
max_side=16384

# known_line LINE: true when LINE (comment already removed) is a known
# "key = value" line.
known_line() {
    local l=$1
    [[ $l =~ $re ]] && return 0
    [[ $l =~ $re_size ]] || return 1
    [[ ${BASH_REMATCH[1]} == off ]] && return 0
    (( 10#${BASH_REMATCH[2]} <= max_side && 10#${BASH_REMATCH[3]} <= max_side ))
}

fails=0
good_witnesses=(
    'reduction = even-ceil'
    'denoise = off'
    'temporal = t3'
    'min-size = off'
    'min-size = 1280x720'
    'min-size = 1x1'
    'min-size = 16384x16384'
)
broken_witnesses=(
    'min-size = 1280'
    'min-size = 1280x'
    'min-size = x720'
    'min-size = 0x720'
    'min-size = 1280x0'
    'min-size = 16385x720'
    'min-size = 1280x16385'
    'min-size = 1280X720'
    'min-size = 1280x720x2'
    'min-size = 1280 x 720'
    'min-size = -1280x720'
    'min-size = 01280x720'
    'min-size = 720p'
    'min-size = on'
    'min-size ='
    'minsize = 1280x720'
    'min_size = 1280x720'
    'min-size=1280x720'
    'temporal = t4'
)
for w in "${good_witnesses[@]}"; do
    known_line "$w" || { echo "checker: good witness rejected: $w" >&2; fails=$((fails + 1)); }
done
for w in "${broken_witnesses[@]}"; do
    if known_line "$w"; then
        echo "checker: broken witness accepted: $w" >&2
        fails=$((fails + 1))
    fi
done
echo "checker: ${#good_witnesses[@]} good and ${#broken_witnesses[@]} broken witnesses, $fails wrong"

n=0 kept=0 bad=0 sizes=0 size_value= line=
while IFS= read -r line || [[ -n $line ]]; do
    n=$((n + 1))
    line=${line%%#*}
    [[ $line =~ ^[[:space:]]*$ ]] && continue
    if known_line "$line"; then
        kept=$((kept + 1))
        if [[ $line =~ ^min-size\ =\ ([^[:space:]]+) ]]; then
            sizes=$((sizes + 1))
            size_value=${BASH_REMATCH[1]}
        fi
    else
        echo "software-isp.conf:$n: unknown line: $line" >&2
        bad=$((bad + 1))
    fi
done < "$file"

echo "software-isp.conf: $kept known lines, $bad unknown"
if (( sizes != 1 )); then
    echo "software-isp.conf: $sizes min-size lines, expected 1" >&2
    bad=$((bad + 1))
elif [[ $size_value != "$expect_min_size" ]]; then
    echo "software-isp.conf: min-size = $size_value, expected $expect_min_size" >&2
    bad=$((bad + 1))
else
    echo "software-isp.conf: min-size = $size_value"
fi
(( fails == 0 && bad == 0 && kept > 0 ))
