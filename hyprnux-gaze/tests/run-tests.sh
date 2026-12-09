#!/bin/bash
# hyprnux-gaze tests: one throwaway archlinux container (unique --name,
# removed on exit). Builds the package as a non-root user (its check() runs
# Gaze's tests), installs it there, then checks what it installed and the
# PAM guard. Never touches the host.
#
#   tests/run-tests.sh [--out DIR] [--host-versions] [--ram]
#
# --out DIR: also copy the built package and the build log to DIR.
# --host-versions: build against the packages installed on this machine. The
#   container takes this machine's sync databases and package cache, both
#   read-only, and installs from them without refreshing, so the package
#   installs here with one pacman -U.
# --ram: /usr, /home and the package cache of the container live in memory
#   (needs CAP_SYS_ADMIN for the /usr overlay), for a machine short on disk.
set -uo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTAINER="hyprnux-gaze-test-$$-$(date +%s)"
IMAGE="archlinux:base-devel"
OUT=
HOST_VERSIONS=
RAM=
while (( $# )); do
    case $1 in
        --out) OUT=${2:?--out needs a folder}; mkdir -p "$OUT"; shift ;;
        --host-versions) HOST_VERSIONS=1 ;;
        --ram) RAM=1 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
# The recipe: the PKGBUILD in this folder, else the one in the recipes
# repository beside it. Its folder is what goes into the container.
RECIPE_DIR=$PKG_DIR
[[ -f $RECIPE_DIR/PKGBUILD ]] || RECIPE_DIR=$PKG_DIR/../../hyprnux-packages/hyprnux-gaze
if [[ ! -f $RECIPE_DIR/PKGBUILD ]]; then
    echo "skipped: hyprnux-gaze/PKGBUILD is not in this repository" >&2
    exit 0
fi
# The libraries the programs link, compared with this machine's when pinned.
LINKED=(opencv glib2 glibc gcc-libs gstreamer gst-plugins-base-libs tpm2-tss pam dbus systemd)

failures=0
pass() { echo "PASS: $*"; }
fail() { echo "FAIL: $*"; failures=$((failures + 1)); }

echo "== container: $CONTAINER (image $IMAGE) =="
cleanup() { docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; }
trap cleanup EXIT

run_opts=()
if [[ -n $HOST_VERSIONS ]]; then
    run_opts+=(-v /var/lib/pacman/sync:/host/sync:ro -v /var/cache/pacman/pkg:/host/cache:ro)
fi
if [[ -n $RAM ]]; then
    run_opts+=(--cap-add SYS_ADMIN --tmpfs /ram:rw,exec,size=12g --tmpfs /home:rw,exec,size=20g
        --tmpfs /var/cache/pacman/pkg:rw,size=6g)
fi
docker run -d --name "$CONTAINER" "${run_opts[@]}" "$IMAGE" sleep infinity >/dev/null
if [[ -n $RAM ]]; then
    docker exec "$CONTAINER" bash -c 'mkdir -p /ram/up /ram/work
        mount -t overlay overlay -o lowerdir=/usr,upperdir=/ram/up,workdir=/ram/work /usr' \
        || { echo "== /usr overlay FAILED =="; exit 1; }
fi
docker cp "$PKG_DIR/." "$CONTAINER:/opt/hyprnux-gaze"
# When the recipe lives in the recipes repository, its PKGBUILD goes on top.
[[ $RECIPE_DIR == "$PKG_DIR" ]] || docker cp "$RECIPE_DIR/PKGBUILD" "$CONTAINER:/opt/hyprnux-gaze/"

echo "== dependencies =="
docker exec -e HOST_VERSIONS="$HOST_VERSIONS" "$CONTAINER" bash -c '
    set -euo pipefail
    if [[ -n $HOST_VERSIONS ]]; then
        # The host databases, never refreshed; the host cache first, then mirrors.
        cp /host/sync/core.db /host/sync/extra.db /var/lib/pacman/sync/
        sed -i "s|^#\?CacheDir.*|CacheDir = /var/cache/pacman/pkg/\nCacheDir = /host/cache/|" /etc/pacman.conf
        pacman -S --noconfirm archlinux-keyring >/dev/null
        pacman -Suu --noconfirm >/dev/null
    else
        pacman -Syu --noconfirm >/dev/null
    fi
    deps=$(cd /opt/hyprnux-gaze && bash -c "source PKGBUILD >/dev/null; printf \"%s\n\" \"\${depends[@]}\" \"\${makedepends[@]}\" \"\${checkdepends[@]}\"")
    pacman -S --noconfirm --needed $deps >/dev/null
    pacman -Q onnxruntime-cpu opencv rust clang
    useradd -m builder
    chown -R builder:builder /opt/hyprnux-gaze
' || { echo "== dependencies FAILED =="; exit 1; }

echo "== build (makepkg as non-root, check() included) =="
docker exec -u builder -w /opt/hyprnux-gaze "$CONTAINER" bash -c '
    set -euo pipefail
    mkdir -p ~/build ~/pkgdest ~/sources
    export BUILDDIR=~/build PKGDEST=~/pkgdest SRCDEST=~/sources
    makepkg -f --noconfirm > ~/build.log 2>&1 || { tail -80 ~/build.log; exit 1; }
    tail -5 ~/build.log
    # The git source sum, for sha256sums.
    makepkg -g > ~/sums.txt 2>/dev/null
    head -1 ~/sums.txt
    ls ~/pkgdest
'
build_rc=$?
if [[ -n $OUT ]]; then
    # docker exec, not docker cp: with --ram, /home is a tmpfs docker cp cannot read.
    docker exec "$CONTAINER" cat /home/builder/build.log > "$OUT/build.log" 2>/dev/null || true
fi
(( build_rc == 0 )) || { echo "== build FAILED =="; exit 1; }
if [[ -n $HOST_VERSIONS ]]; then
    here=$(pacman -Q "${LINKED[@]}" 2>&1)
    there=$(docker exec "$CONTAINER" pacman -Q "${LINKED[@]}" 2>&1)
    if [[ $here == "$there" ]]; then
        pass "built against this machine's ${LINKED[*]}"
    else
        fail "versions differ from this machine: $(diff <(echo "$here") <(echo "$there") | grep '^[<>]' | tr '\n' ' ')"
    fi
fi
if [[ -n $OUT ]]; then
    docker exec "$CONTAINER" bash -c 'ls /home/builder/pkgdest/*.pkg.tar.zst' | while read -r f; do
        docker exec "$CONTAINER" cat "$f" < /dev/null > "$OUT/${f##*/}"
    done
fi

echo "== install =="
docker exec "$CONTAINER" bash -c 'pacman -U --noconfirm /home/builder/pkgdest/hyprnux-gaze-*.pkg.tar.zst' >/dev/null \
    || { echo "== install FAILED =="; exit 1; }

# _in <shell code>: runs it in the container as root.
_in() { docker exec "$CONTAINER" bash -c "$1"; }

echo "== package contents =="
if _in 'pacman -Qip /home/builder/pkgdest/hyprnux-gaze-*.pkg.tar.zst | grep -qx "Install Script  : No"'; then
    pass "no install script"
else
    fail "the package has an install script"
fi
if _in 'pacman -Qi hyprnux-gaze | sed -n "/^Depends On/,/^[A-Z]/p" | grep -qw onnxruntime-cpu'; then
    pass "Depends On lists onnxruntime-cpu (no provider question)"
else
    fail "Depends On does not list onnxruntime-cpu"
fi
if _in 'pacman -Qlq hyprnux-gaze | grep -E "^/(etc|usr/lib)/pam\.d/"'; then
    fail "the package ships a PAM stack"
else
    pass "no PAM stack in the package"
fi
for f in /usr/bin/gazed /usr/bin/gaze /usr/lib/security/pam_gaze.so /etc/gaze/config.toml \
    /usr/lib/systemd/system/gazed.service /usr/share/dbus-1/system.d/com.gundulabs.Gaze.conf \
    /usr/share/polkit-1/actions/com.gundulabs.gaze.policy /usr/share/polkit-1/rules.d/50-hyprnux-gaze.rules \
    /usr/lib/systemd/system-preset/80-hyprnux-gaze.preset /usr/share/licenses/hyprnux-gaze/NOTICE; do
    if _in "test -f $f"; then pass "installed $f"; else fail "missing $f"; fi
done
models=$(_in 'stat -c "%U:%G %a %n" /usr/share/gaze/models /usr/share/gaze/models/*')
echo "$models"
if [[ $(grep -c '^root:root 644 /usr/share/gaze/models/.*\.onnx$' <<< "$models") == 5 ]] \
    && grep -qx 'root:root 755 /usr/share/gaze/models' <<< "$models"; then
    pass "five weights, root's, 0644 in a 0755 folder"
else
    fail "weights tree"
fi
if _in 'ldd /usr/bin/gazed /usr/bin/gaze /usr/lib/security/pam_gaze.so | grep "not found"'; then
    fail "a library is missing"
else
    pass "every library resolves"
fi
if version=$(_in 'gaze --version' 2>&1); then pass "gaze --version: $version"; else fail "gaze --version: $version"; fi

echo "== IR node held by another program =="
# check() runs these without a camera: a held node is waited on (inotify close events) and
# reported busy after the bound, the emitter only engages with the wait's token, and the
# start-up reset leaves another program's emitter alone.
for t in \
    camera::node_wait::tests::a_node_held_past_the_wait_is_busy_and_asked_only_twice \
    camera::node_wait::tests::the_owner_closing_ends_the_wait_at_once \
    camera::node_wait::tests::a_close_that_still_finds_an_owner_is_asked_again_shortly \
    daemon::tests::an_ir_node_held_past_the_wait_fails_the_capture_as_busy \
    daemon::tests::the_start_reset_puts_the_emitter_off_unless_another_program_streams; do
    if _in "grep -qxF 'test $t ... ok' /home/builder/build.log"; then
        pass "check() passed ${t##*::}"
    else
        fail "check() did not pass $t"
    fi
done
# The three IR capture paths (verify, enrolment with and without RGB) wait before the emitter.
daemon=/home/builder/build/hyprnux-gaze/src/gaze/crates/gazed/src/daemon
waits=$(_in "cat $daemon/verify.rs $daemon/interface.rs | grep -c 'ir_node_free(&ir_node_clone, &stop_clone)'")
engages=$(_in "cat $daemon/verify.rs $daemon/interface.rs | grep -c 'EmitterGuard::engage('")
if [[ $waits == 3 && $engages == 3 ]]; then
    pass "the 3 IR capture paths wait for the node before EmitterGuard::engage"
else
    fail "IR capture paths: $waits waits for $engages EmitterGuard::engage calls, want 3 and 3"
fi

echo "== the unit stays off =="
if [[ $(_in 'systemctl preset gazed.service >/dev/null 2>&1; systemctl is-enabled gazed.service' 2>&1) == disabled ]]; then
    pass "gazed.service disabled after preset"
else
    fail "gazed.service is not disabled after preset"
fi
if verify=$(_in 'systemd-analyze verify /usr/lib/systemd/system/gazed.service' 2>&1); then
    pass "systemd-analyze verify"
else
    fail "systemd-analyze verify: $verify"
fi

echo "== polkit =="
# _polkit <rules.d file content or "">: restarts polkitd with the package's
# rule (or, given, a test copy in its place) and waits for its bus name; its
# output is in /root/pk.log. Rules compile before the name is taken.
_polkit() {
    _in "pkill -x polkitd; mkdir -p /run/dbus; [ -S /run/dbus/system_bus_socket ] || dbus-daemon --system --fork --nopidfile
         cp /opt/hyprnux-gaze/50-hyprnux-gaze.rules /usr/share/polkit-1/rules.d/50-hyprnux-gaze.rules
         rm -f /usr/share/polkit-1/rules.d/10-test-broken.rules
         $1
         (/usr/lib/polkit-1/polkitd > /root/pk.log 2>&1 &)
         gdbus wait --system --timeout 10 org.freedesktop.PolicyKit1"
}
# _result <action>: polkit.result for a process of the builder account, which
# has no login session (neither local nor active).
_result() {
    _in "runuser -u builder -- bash -c 'pkcheck --action-id $1 --process \$\$' 2>&1 | sed -n 's/^polkit\\\\56result=//p'"
}
_polkit ""
if _in 'grep -q "Error compiling" /root/pk.log'; then
    fail "polkitd does not compile 50-hyprnux-gaze.rules: $(_in 'cat /root/pk.log')"
else
    pass "polkitd compiles 50-hyprnux-gaze.rules"
fi
got=$(_result com.gundulabs.gaze.manage-faces)
[[ $got == auth_admin_keep || $got == auth_admin ]] \
    && pass "outside a session, own faces keep upstream's admin check ($got)" \
    || fail "outside a session, own faces: $got"
_polkit 'echo "polkit.addRule(function (a, s) { broken" > /usr/share/polkit-1/rules.d/10-test-broken.rules'
if _in 'grep -q "Error compiling" /root/pk.log'; then
    pass "a broken rule is reported (the check above can fail)"
else
    fail "a broken rule went unreported"
fi
# A test copy where every subject counts as local and active.
_polkit 'sed -i "s/subject.local && subject.active/true/" /usr/share/polkit-1/rules.d/50-hyprnux-gaze.rules'
got=$(_result com.gundulabs.gaze.manage-faces)
[[ $got == auth_self_keep ]] && pass "in a session, own faces: auth_self_keep" || fail "in a session, own faces: $got"
got=$(_result com.gundulabs.gaze.manage-other-users)
[[ $got == auth_admin ]] && pass "in a session, another account's faces: auth_admin" || fail "another account's faces: $got"
_polkit ""

echo "== PAM guard =="
guard=/opt/hyprnux-gaze/pam-guard.sh
if _in "bash $guard /"; then
    pass "the installed system: no pam_gaze or pam_u2f in the five services"
else
    fail "the installed system fails the guard"
fi
# _mutant <name> <want rc: 0 or 1> <shell code run in a copy at $r>
_mutant() {
    local name=$1 want=$2 code=$3 got
    _in "r=\$(mktemp -d); mkdir -p \$r/etc \$r/usr/lib; cp -a /etc/pam.d \$r/etc/; cp -a /usr/lib/pam.d \$r/usr/lib/ 2>/dev/null; $code; bash $guard \$r" >/dev/null 2>&1
    got=$?
    (( got > 0 )) && got=1
    if [[ $got == "$want" ]]; then pass "guard, $name"; else fail "guard, $name (rc $got, want $want)"; fi
}
_mutant "pam_gaze in sudo fails" 1 'echo "auth sufficient pam_gaze.so" >> $r/etc/pam.d/sudo'
_mutant "pam_u2f by path in system-auth fails" 1 'sed -i "1a auth sufficient /usr/lib/security/pam_u2f.so cue" $r/etc/pam.d/system-auth'
_mutant "pam_gaze_grosshack in login fails" 1 'echo "-auth [success=1 default=ignore] pam_gaze_grosshack.so" >> $r/etc/pam.d/login'
_mutant "pam_gaze through an included file in su fails" 1 'echo "auth sufficient pam_gaze.so" > $r/etc/pam.d/x-face; sed -i "1a auth include x-face" $r/etc/pam.d/su'
_mutant "pam_u2f in polkit-1 under /usr/lib/pam.d fails" 1 'rm -f $r/etc/pam.d/polkit-1; mkdir -p $r/usr/lib/pam.d; printf "auth sufficient pam_u2f.so\nauth include system-auth\n" > $r/usr/lib/pam.d/polkit-1'
_mutant "a commented pam_gaze line passes" 0 'echo "#auth sufficient pam_gaze.so" >> $r/etc/pam.d/sudo'
_mutant "an include loop passes" 0 'echo "auth include system-auth" > $r/etc/pam.d/x-loop; sed -i "1a auth include x-loop" $r/etc/pam.d/system-auth'

echo
if (( failures )); then
    echo "== $failures FAILED =="
    exit 1
fi
echo "== all passed =="
