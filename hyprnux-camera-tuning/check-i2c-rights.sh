#!/usr/bin/env bash
# Hyprnux (hyprnux-camera-tuning): checks the rights of every /dev/i2c-N, read
# only. Run it as your user after the install and a reboot:
#
#   /usr/lib/hyprnux-camera/check-i2c-rights
#
# A camera bus, as i2c-camera-bus classes it, must be root:root 0600 without
# ACL. Any other bus keeps the rights the other rules give it: i2c-tools'
# group and 0660, and on a display bus (ddcutil's rule) the uaccess ACL of the
# seat's user; root:root 0600 when i2c-tools is not installed. One line per
# bus; exit 0 when every bus is right, 1 otherwise.
set -euo pipefail
export LC_ALL=C

sysfs=${HYPRNUX_SYSFS:-/sys}
devdir=${HYPRNUX_DEV:-/dev}
here=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
helper=${HYPRNUX_I2C_CAMERA_BUS:-$here/i2c-camera-bus}
[[ -x $helper ]] || { echo "check-i2c-rights: no helper at $helper" >&2; exit 1; }

rules_has() {
    [[ -e /etc/udev/rules.d/$1 || -e /usr/lib/udev/rules.d/$1 ]]
}

# The i2c-tools rule and ddcutil's rule, when installed.
if rules_has 45-i2c-tools.rules; then other_owner=root:i2c other_mode=660
else other_owner=root:root other_mode=600; fi
ddcutil=0
rules_has 60-ddcutil-i2c.rules && ddcutil=1

# ddcutil's rule: a display adapter (PCI class 0x03*) above the bus.
is_display_bus() {
    local dir class
    dir=$(readlink -e -- "$sysfs/bus/i2c/devices/i2c-$1") || return 1
    while [[ $dir == "$sysfs/devices/"* ]]; do
        class=
        if [[ -r $dir/class ]]; then
            IFS= read -r class < "$dir/class" || true
        fi
        [[ $class == 0x03* ]] && return 0
        dir=${dir%/*}
    done
    return 1
}

shopt -s nullglob
nodes=()
for node in "$devdir"/i2c-*; do
    [[ ${node##*/} =~ ^i2c-[0-9]+$ ]] && nodes+=("${node##*/i2c-}")
done
if (( ${#nodes[@]} == 0 )); then
    echo "check-i2c-rights: no /dev/i2c-N (i2c-dev not loaded?)"
    exit 1
fi
mapfile -t nodes < <(printf '%s\n' "${nodes[@]}" | sort -n)

bad=0 ok=0
for n in "${nodes[@]}"; do
    node=$devdir/i2c-$n
    rc=0
    "$helper" "i2c-$n" >/dev/null 2>&1 || rc=$?
    case $rc in
        0) kind=camera ;;
        1) if (( ddcutil )) && is_display_bus "$n"; then kind=display; else kind=other; fi ;;
        *) echo "i2c-$n FAIL helper exit $rc"; bad=$((bad + 1)); continue ;;
    esac
    owner=$(stat -c '%U:%G' -- "$node")
    mode=$(stat -c '%a' -- "$node")
    acl=no
    [[ -n $(getfacl -p --skip-base -- "$node" 2>/dev/null) ]] && acl=yes
    case $kind in
        camera)  want_owner=root:root want_mode=600 want_acl=no ;;
        display) want_owner=$other_owner want_mode=$other_mode want_acl=yes ;;
        other)   want_owner=$other_owner want_mode=$other_mode want_acl=no ;;
    esac
    got="$owner $mode acl=$acl"
    want="$want_owner $want_mode acl=$want_acl"
    if [[ $got == "$want" ]]; then
        echo "i2c-$n $kind $got OK"
        ok=$((ok + 1))
    else
        echo "i2c-$n $kind $got FAIL (want $want)"
        bad=$((bad + 1))
    fi
done
rules_has 70-hyprnux-camera-i2c.rules || echo "note: 70-hyprnux-camera-i2c.rules is not installed"
echo "buses: ${#nodes[@]}, ok: $ok, fail: $bad"
(( bad == 0 ))
