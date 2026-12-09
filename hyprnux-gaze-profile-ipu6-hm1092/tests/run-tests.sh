#!/bin/bash
# hyprnux-gaze-profile-ipu6-hm1092 tests: a throwaway archlinux container with
# systemd as PID 1 (CAP_SYS_ADMIN and a private cgroup namespace, no
# --privileged, no host device, no camera), pinned to this machine: its sync
# databases and package cache, read-only, never refreshed; /usr and the
# package cache in memory. Builds this package, installs it with hyprnux-gaze
# in one pacman -U, checks the drop-in, enables gazed and reads the seven
# settings back with `gaze config get`. Never touches the host.
#
#   tests/run-tests.sh [--out DIR] [--gaze PKG] [--ram]
#
# --gaze PKG: the hyprnux-gaze package to install. Without it, hyprnux-gaze's
#   own tests/run-tests.sh builds one first (--host-versions, and --ram if
#   given), into DIR.
# --out DIR: where the built packages and logs go (default: a new folder
#   under ${TMPDIR:-/var/tmp}).
set -uo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GAZE_DIR="$(cd "$PKG_DIR/../hyprnux-gaze" && pwd)"
C="hyprnux-gaze-profile-test-$$-$(date +%s)"
OUT= GAZE= RAM=
while (( $# )); do
    case $1 in
        --out) OUT=${2:?--out needs a folder}; shift ;;
        --gaze) GAZE=${2:?--gaze needs a package}; shift ;;
        --ram) RAM=--ram ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
# The recipe: the PKGBUILD in this folder, else the one in the recipes
# repository beside it. Its folder is what goes into the container.
RECIPE_DIR=$PKG_DIR
[[ -f $RECIPE_DIR/PKGBUILD ]] || RECIPE_DIR=$PKG_DIR/../../hyprnux-packages/hyprnux-gaze-profile-ipu6-hm1092
if [[ ! -f $RECIPE_DIR/PKGBUILD ]]; then
    echo "skipped: hyprnux-gaze-profile-ipu6-hm1092/PKGBUILD is not in this repository" >&2
    exit 0
fi
[[ -n $OUT ]] || OUT=$(mktemp -d "${TMPDIR:-/var/tmp}/hyprnux-gaze-profile.XXXXXX")
mkdir -p "$OUT"
if [[ -z $GAZE ]]; then
    echo "== hyprnux-gaze (its own tests) =="
    bash "$GAZE_DIR/tests/run-tests.sh" --out "$OUT" --host-versions $RAM || { echo "== hyprnux-gaze FAILED =="; exit 1; }
    GAZE=$(ls "$OUT"/hyprnux-gaze-[0-9]*-x86_64.pkg.tar.zst | tail -1)
fi
[[ -f $GAZE ]] || { echo "no hyprnux-gaze package: $GAZE" >&2; exit 2; }

failures=0
pass() { echo "PASS: $*"; }
fail() { echo "FAIL: $*"; failures=$((failures + 1)); }
_in() { docker exec "$C" bash -c "$1"; }
cleanup() { docker rm -f "$C" >/dev/null 2>&1 || true; }
trap cleanup EXIT

echo "== container: $C =="
docker run -d -t --name "$C" --cgroupns=private --cap-add SYS_ADMIN \
    --tmpfs /run --tmpfs /run/lock --tmpfs /tmp -e container=docker \
    -v /var/lib/pacman/sync:/host/sync:ro -v /var/cache/pacman/pkg:/host/cache:ro \
    --tmpfs /var/cache/pacman/pkg:rw,size=6g --tmpfs /ram:rw,exec,size=8g archlinux:base-devel \
    bash -c 'mkdir -p /ram/up /ram/work && mount -t overlay overlay -o lowerdir=/usr,upperdir=/ram/up,workdir=/ram/work /usr && ln -sf /dev/null /etc/systemd/system/systemd-firstboot.service && umount /sys/fs/cgroup && mount -t cgroup2 -o rw,nsdelegate cgroup2 /sys/fs/cgroup && exec /usr/lib/systemd/systemd' >/dev/null
st=
for _ in $(seq 60); do st=$(_in 'systemctl is-system-running --wait' 2>/dev/null) && break; [[ -n $st ]] && break; sleep 1; done
echo "boot: $st"
docker cp "$GAZE" "$C:/root/"
docker cp "$PKG_DIR/." "$C:/opt/profile"
# When the recipe lives in the recipes repository, its PKGBUILD goes on top.
[[ $RECIPE_DIR == "$PKG_DIR" ]] || docker cp "$RECIPE_DIR/PKGBUILD" "$C:/opt/profile/"
_in 'cp /host/sync/core.db /host/sync/extra.db /var/lib/pacman/sync/
     sed -i "s|^#\?CacheDir.*|CacheDir = /var/cache/pacman/pkg/\nCacheDir = /host/cache/|" /etc/pacman.conf
     { pacman -S --noconfirm archlinux-keyring && pacman -Suu --noconfirm; } >/root/deps.log 2>&1' \
    || { echo "== dependencies FAILED =="; exit 1; }

echo "== build (makepkg as non-root, check() included) =="
_in 'useradd -m builder && chown -R builder:builder /opt/profile
     runuser -u builder -- bash -c "cd /opt/profile && PKGDEST=/home/builder makepkg -f --noconfirm --nodeps" > /root/build.log 2>&1' \
    || { _in 'tail -30 /root/build.log'; echo "== build FAILED =="; exit 1; }
_in 'cat /root/build.log' > "$OUT/profile-build.log"
PROFILE=$(_in 'ls /home/builder/hyprnux-gaze-profile-ipu6-hm1092-*.pkg.tar.zst')
_in "cat $PROFILE" > "$OUT/${PROFILE##*/}"
pass "built ${PROFILE##*/}"

# The real hyprnux-camera-ir-dkms would build a module and need linux-headers:
# an empty stand-in with the same name and version satisfies the dependency.
echo "== stand-in hyprnux-camera-ir-dkms 20261116-1 (empty, arch any) =="
_in 'mkdir -p /opt/dkms-stub && cat > /opt/dkms-stub/PKGBUILD <<"EOS"
pkgname=hyprnux-camera-ir-dkms
pkgver=20261116
pkgrel=1
pkgdesc="Empty stand-in for the tests"
arch=(any)
license=(CC0-1.0)
EOS
     chown -R builder:builder /opt/dkms-stub
     runuser -u builder -- bash -c "cd /opt/dkms-stub && PKGDEST=/home/builder makepkg -f --noconfirm --nodeps" > /root/dkms-stub.log 2>&1' \
    || { _in 'tail -30 /root/dkms-stub.log'; echo "== stand-in build FAILED =="; exit 1; }
STUB=$(_in 'ls /home/builder/hyprnux-camera-ir-dkms-*.pkg.tar.zst')
if _in "pacman -U --noconfirm $STUB > /root/stub-install.log 2>&1"; then
    pass "installed the stand-in ${STUB##*/}"
else
    _in 'tail -20 /root/stub-install.log'; fail "stand-in install"; exit 1
fi

echo "== install both, one pacman -U =="
if _in "pacman -U --noconfirm /root/${GAZE##*/} $PROFILE > /root/install.log 2>&1"; then
    pass "pacman -U hyprnux-gaze hyprnux-gaze-profile-ipu6-hm1092"
else
    _in 'tail -20 /root/install.log'; fail "install"; exit 1
fi
deps=$(_in 'pacman -Qi hyprnux-gaze-profile-ipu6-hm1092' | grep -E '^Depends On')
[[ $deps == *'hyprnux-gaze>=0.5.1.r7.gbb56b3c-16'* && $deps == *'hyprnux-camera-ir-dkms>=20261116-1'* ]] \
    && pass "Depends On: hyprnux-gaze>=0.5.1.r7.gbb56b3c-16, hyprnux-camera-ir-dkms>=20261116-1" || fail "$deps"
f=/etc/gaze/config.d/50-ipu6-hm1092.toml
st=$(_in "stat -c '%U:%G %a' /etc/gaze/config.d $f" | tr '\n' ' ')
[[ $st == "root:root 755 root:root 644 " ]] && pass "drop-in root's, 0644 in a 0755 folder" || fail "drop-in rights: $st"
st=$(_in "pacman -Qoq $f")
[[ $st == hyprnux-gaze-profile-ipu6-hm1092 ]] && pass "$f belongs to $st" || fail "owner package: $st"
_in "cmp -s $f /opt/profile/50-ipu6-hm1092.toml" && pass "drop-in = the package's file" || fail "drop-in content"

echo "== enable and start gazed (no camera) =="
_in 'systemctl enable --now gazed.service; echo "enable --now rc=$?"'
_in 'gdbus wait --system --timeout 60 com.gundulabs.Gaze' && pass "gazed owns com.gundulabs.Gaze" || fail "gazed never took its bus name"
st=$(_in 'systemctl is-enabled gazed.service; systemctl is-active gazed.service' | tr '\n' ' ')
[[ $st == "enabled active " ]] && pass "gazed.service: $st" || fail "gazed.service: $st"

echo "== the merged settings, through gazed =="
while IFS='|' read -r key want; do
    got=$(_in "gaze config get $key" 2>&1)
    [[ $got == "$want" ]] && pass "gaze config get $key = $got" || fail "gaze config get $key: $got (want $want)"
done <<'KEYS'
cameras.ir|name:Intel IPU6 ISYS Capture 8
cameras.emitter_enabled|true
cameras.ir_emitter_device|name:hm1092
cameras.ir_emitter_control|illuminator_1
cameras.ir_rotation|0
cameras.ir_mirror|false
cameras.ir_sensor_controls|["exposure=720"]
KEYS
# gazed may save config.toml at its first start (no TPM here): the drop-in's
# values must not move into it.
cfg=$(_in "grep -nE '^(ir|emitter_enabled|ir_emitter_device|ir_emitter_control|ir_rotation|ir_mirror|ir_sensor_controls) *=' /etc/gaze/config.toml")
if [[ $cfg == *'ir = ""'* && $cfg == *'emitter_enabled = false'* && $cfg != *ir_emitter* && $cfg != *ir_rotation* && $cfg != *ir_mirror* && $cfg != *ir_sensor_controls* ]]; then
    pass "config.toml keeps its own IR values: ${cfg//$'\n'/ }"
else
    fail "config.toml took drop-in values: ${cfg//$'\n'/ }"
fi

echo "== no sensor: a warning, gazed stays up =="
_in 'journalctl -b -u gazed.service --no-pager -o cat' > "$OUT/profile-gazed-journal.txt"
grep -E 'ir_emitter_device|IR emitter|cameras.ir|config.d' "$OUT/profile-gazed-journal.txt"
grep -q 'ir_emitter_device "name:hm1092" is not usable yet' "$OUT/profile-gazed-journal.txt" \
    && pass "the missing hm1092 sub-device is a warning" || fail "no warning for the missing sub-device"
if grep -E 'ERROR' "$OUT/profile-gazed-journal.txt"; then fail "gazed logged an error"; else pass "no ERROR line"; fi
[[ $(_in 'systemctl is-active gazed.service; systemctl show -p NRestarts --value gazed.service' | tr '\n' ' ') == "active 0 " ]] \
    && pass "gazed still active, never restarted" || fail "gazed: $(_in 'systemctl is-active gazed.service; systemctl show -p NRestarts --value gazed.service' | tr '\n' ' ')"

echo
if (( failures )); then echo "== $failures FAILED =="; exit 1; fi
echo "== all passed =="
