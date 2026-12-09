#!/usr/bin/env bash
# Out of kernel test of the hm1092 illuminator logic: pulses, the 10 s limit
# and the keepalive. Copies the HM1092_IR_ defines and every hm1092_ir_
# function of drivers/hm1092/hm1092.c word for word, builds them with
# hm1092-ir-test.c (stand-ins for the kernel calls) and runs the scenarios.
# No device, no module, no root. Writes only in <output folder>.
#
#   tests/hm1092-ir-test.sh <output folder>
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
src=$here/../drivers/hm1092/hm1092.c
out=${1:?usage: hm1092-ir-test.sh <output folder>}
mkdir -p -- "$out"

{
    printf '/* Copied from %s by hm1092-ir-test.sh. */\n' "${src##*/packages/}"
    grep -E '^#define HM1092_(IR_|CID_IR_)' "$src"
    awk '
        /^static [^(]*[ *]hm1092_ir_[a-z_]+\(/ { copy = 1 }
        copy { print }
        copy && /^}/ { copy = 0; print "" }
    ' "$src"
} >| "$out/hm1092-ir-extract.c"

for f in hm1092_ir_set hm1092_ir_work hm1092_ir_kick hm1092_ir_arm \
         hm1092_ir_keepalive hm1092_ir_disarm hm1092_ir_request; do
    grep -q "^static [^(]*[ *]$f(" "$out/hm1092-ir-extract.c" ||
        { echo "hm1092-ir-test: $f absent of hm1092.c"; exit 1; }
done

# V4L2_CID_USER_BASE is only used by HM1092_CID_IR_KEEPALIVE.
gcc -std=gnu11 -Wall -Wextra -Werror -O1 -DV4L2_CID_USER_BASE=0x00980900 \
    -I "$out" -o "$out/hm1092-ir-test" "$here/hm1092-ir-test.c"
"$out/hm1092-ir-test"
