#!/usr/bin/env bash
# Tests i2c-camera-bus on a fake sysfs and a fake /dev (plain files for the
# nodes), built in a new folder under BASE-DIR; nothing outside it is read
# or written, nothing is removed.
#
#   tests/test-i2c-camera-bus.sh BASE-DIR [HELPER]
#
# HELPER defaults to ../i2c-camera-bus. Run as your user, chown root:root
# fails (and setfacl may, on a file system without ACL): those failures must
# show in the helper's output and exit code, and the node must still end
# 0600. Run as root, the lock must succeed whole.
set -euo pipefail
export LC_ALL=C

[[ $# -ge 1 && $# -le 2 && -d $1 ]] || { echo "usage: $0 BASE-DIR [HELPER]" >&2; exit 2; }
helper=${2:-$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/../i2c-camera-bus}
helper=$(readlink -e -- "$helper")
work=$(readlink -e -- "$1")/i2c-camera-bus-test.$(date +%Y%m%d-%H%M%S).$$
mkdir -- "$work"
sys=$work/sys
dev=$work/dev
mkdir -p -- "$sys/bus/i2c/devices" "$dev"
echo "test tree: $work"

# adapter N PARENT NAME: an I2C adapter under $sys/devices/PARENT, its
# i2c-dev child, its bus link and a /dev/i2c-N file (0660).
adapter() {
    local n=$1 dir=$sys/devices/$2/i2c-$1
    mkdir -p -- "$dir/i2c-dev/i2c-$n"
    printf '%s\n' "$3" > "$dir/name"
    printf '%s\n' "$3" > "$dir/i2c-dev/i2c-$n/name"
    ln -s -- "$sys/bus/i2c" "$dir/subsystem"
    ln -s -- "$dir" "$sys/bus/i2c/devices/i2c-$n"
    if [[ ${4:-node} == node ]]; then
        : > "$dev/i2c-$n"
        chmod 0660 -- "$dev/i2c-$n"
    fi
}
# client ADAPTER-DIR NAME [SUBDEV]: an I2C client, with a V4L2 subdevice when
# SUBDEV is given.
client() {
    local dir=$1/$2
    mkdir -p -- "$dir"
    printf '%s\n' "$2" > "$dir/name"
    ln -s -- "$sys/bus/i2c" "$dir/subsystem"
    ln -s -- "$dir" "$sys/bus/i2c/devices/$2"
    if [[ -n ${3:-} ]]; then
        mkdir -p -- "$dir/video4linux/$3"
        printf '%s\n' "$3" > "$dir/video4linux/$3/name"
    fi
}

usb=pci0000:00/0000:00:14.0/usb3/3-1/3-1:1.0
mkdir -p -- "$sys/devices/pci0000:00/0000:00:02.0" "$sys/devices/pci0000:00/0000:00:05.0/video4linux/v4l-subdev0"
echo 0x030000 > "$sys/devices/pci0000:00/0000:00:02.0/class"
# 1: USB-IO bridge, its client without a subdevice yet.
adapter 1 "$usb/usbio.usbio-i2c.0" usbio-i2c.0
client "$sys/devices/$usb/usbio.usbio-i2c.0/i2c-1" i2c-TEST0001:00
# 2: DesignWare bus with a bound sensor.
adapter 2 pci0000:00/0000:00:15.0/i2c_designware.0 "Synopsys DesignWare I2C adapter"
client "$sys/devices/pci0000:00/0000:00:15.0/i2c_designware.0/i2c-2" i2c-TEST0002:00 v4l-subdev3
# 3: DesignWare bus with a touchpad.
adapter 3 pci0000:00/0000:00:15.1/i2c_designware.1 "Synopsys DesignWare I2C adapter"
client "$sys/devices/pci0000:00/0000:00:15.1/i2c_designware.1/i2c-3" i2c-TEST0003:00
# 4: a graphics card's bus (PCI class 0x030000), an EDID EEPROM on it.
adapter 4 pci0000:00/0000:00:02.0 "gpu gmbus"
client "$sys/devices/pci0000:00/0000:00:02.0/i2c-4" 4-0050
# 5: a bus with a bound sensor behind an I2C mux, no /dev node yet.
adapter 5 pci0000:00/0000:00:15.2/i2c_designware.2 "Synopsys DesignWare I2C adapter" none
client "$sys/devices/pci0000:00/0000:00:15.2/i2c_designware.2/i2c-5" 5-0070
adapter 6 pci0000:00/0000:00:15.2/i2c_designware.2/i2c-5/5-0070 "i2c-5-mux (chan_id 0)" none
client "$sys/devices/pci0000:00/0000:00:15.2/i2c_designware.2/i2c-5/5-0070/i2c-6" 6-0010 v4l-subdev4

# A /dev/i2c-1 with an ACL entry, as uaccess would leave it.
acl_case=0
if setfacl -m "u:$(id -u):rw" -- "$dev/i2c-1" 2>/dev/null; then acl_case=1; fi

pass=0 fail=0
ok()  { echo "ok   $*"; pass=$((pass + 1)); }
bad() { echo "FAIL $*"; fail=$((fail + 1)); }

# run ARGS...: the helper on the fake tree; sets $out, $err and $rc.
run() {
    rc=0
    out=$(HYPRNUX_SYSFS=$sys HYPRNUX_DEV=$dev "$helper" "$@" 2>"$work/stderr") || rc=$?
    err=$(< "$work/stderr")
}
expect() { # expect WANT-RC WANT-OUT LABEL
    if [[ $rc == "$1" && $out == "$2" ]]; then ok "$3"
    else bad "$3 (exit $rc, out '$out', err '$err')"; fi
}
mode_of() { stat -c '%a' -- "$1"; }

run i2c-1; expect 0 camera "USB-IO bridge bus is a camera bus"
run i2c-2; expect 0 camera "bus with a V4L2 subdevice client is a camera bus"
run i2c-3; expect 1 "not camera" "touchpad bus is not a camera bus"
run i2c-4; expect 1 "not camera" "graphics card bus is not a camera bus"
run i2c-5; expect 0 camera "bus with a sensor behind a mux is a camera bus"
run i2c-9; expect 1 "not camera" "missing bus is not a camera bus"

for arg in "" "i2c-" "i2c-1x" "i2c-1;true" "../i2c-1" "/sys/devices/pci0000:00" "devices/pci0000:00"; do
    run "$arg"; expect 2 "" "refuses '$arg'"
done
for arg in "/sys/devices/pci0000:00/0000:00:15.0/i2c_designware.0/i2c-2" \
           "/devices/../../etc" "/devices/pci0000:00/./x" "/devices/a b" "relative/i2c-2" "i2c-2 i2c-3"; do
    run --lock "$arg"; expect 2 "" "--lock refuses '$arg'"
done
run --lock i2c-1 extra; expect 2 "" "--lock refuses a second argument"

run --lock i2c-3
if [[ $rc == 3 && $(mode_of "$dev/i2c-3") == 660 ]]; then ok "--lock refuses the touchpad bus, node untouched"
else bad "--lock i2c-3: exit $rc, mode $(mode_of "$dev/i2c-3"), err '$err'"; fi
run --lock /devices/pci0000:00/0000:00:15.1/i2c_designware.1/i2c-3/i2c-TEST0003:00
if [[ $rc == 3 && $(mode_of "$dev/i2c-3") == 660 ]]; then ok "--lock refuses the touchpad client, node untouched"
else bad "--lock touchpad client: exit $rc, mode $(mode_of "$dev/i2c-3"), err '$err'"; fi
run --lock i2c-4
if [[ $rc == 3 && $(mode_of "$dev/i2c-4") == 660 ]]; then ok "--lock refuses the graphics card bus, node untouched"
else bad "--lock i2c-4: exit $rc, mode $(mode_of "$dev/i2c-4"), err '$err'"; fi
run --lock /devices/pci0000:00/0000:00:05.0/video4linux/v4l-subdev0
if [[ $rc == 3 ]]; then ok "--lock refuses a V4L2 subdevice that is on no I2C bus"
else bad "--lock non-I2C subdevice: exit $rc, err '$err'"; fi
run --lock /devices/pci0000:00/0000:00:15.2/i2c_designware.2/i2c-5/5-0070/i2c-6/6-0010/video4linux/v4l-subdev4
if [[ $rc == 0 ]]; then ok "--lock on a camera bus without node changes nothing and succeeds"
else bad "--lock bus without node: exit $rc, err '$err'"; fi

# lock_check LABEL NODE: after a --lock on a camera bus, the node is 0600.
# Without root only chown and setfacl may fail, and their failure must show.
lock_check() {
    local label=$1 node=$2 failed
    if [[ $(mode_of "$node") != 600 ]]; then
        bad "$label: mode $(mode_of "$node"), exit $rc, err '$err'"; return
    fi
    if (( EUID == 0 )); then
        if [[ $rc == 0 && $(stat -c '%U:%G' -- "$node") == root:root && -z $(getfacl -p --skip-base -- "$node" 2>/dev/null) ]]; then
            ok "$label: root:root 0600, no ACL"
        else bad "$label: exit $rc, owner $(stat -c '%U:%G' -- "$node"), err '$err'"; fi
        return
    fi
    failed=$(sed -n 's/.*camera bus, failed: //p' <<<"$err")
    if [[ $rc == 1 && $failed =~ chown && ! $failed =~ chmod && $err == *chown:* ]]; then
        ok "$label: 0600; without root, chown reported failed ($failed)"
    else bad "$label: exit $rc, failed '$failed', err '$err'"; fi
    if [[ $failed != *setfacl* ]]; then
        if [[ -z $(getfacl -p --skip-base -- "$node" 2>/dev/null) ]]; then ok "$label: no ACL left"
        else bad "$label: ACL left on the node"; fi
    fi
}
run --lock /devices/pci0000:00/0000:00:15.0/i2c_designware.0/i2c-2/i2c-TEST0002:00/video4linux/v4l-subdev3
lock_check "--lock from the sensor's V4L2 subdevice closes its bus" "$dev/i2c-2"
run --lock i2c-1
lock_check "--lock closes the USB-IO bridge bus" "$dev/i2c-1"
if (( acl_case )); then
    ok "the USB-IO bridge node had an ACL entry before the lock"
fi
for n in 3 4; do
    if [[ $(mode_of "$dev/i2c-$n") == 660 ]]; then ok "i2c-$n kept 0660"
    else bad "i2c-$n changed to $(mode_of "$dev/i2c-$n")"; fi
done

# A symlink in place of a node is never followed.
ln -s -- "$dev/i2c-3" "$dev/i2c-7"
adapter 7 "$usb/usbio.usbio-i2c.7" usbio-i2c.7 none
run --lock i2c-7
if [[ $rc == 1 && $(mode_of "$dev/i2c-3") == 660 ]]; then ok "--lock leaves a symlinked node and its target alone"
else bad "--lock symlinked node: exit $rc, target mode $(mode_of "$dev/i2c-3"), err '$err'"; fi

echo "i2c-camera-bus tests: $pass ok, $fail failed"
(( fail == 0 ))
