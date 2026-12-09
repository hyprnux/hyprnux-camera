#!/usr/bin/bash
# SPDX-License-Identifier: BSD-2-Clause
# Device-free test of packaging/preview/hyprnux-camera-stack-preview.
#
# No camera, no infrared sensor, no window, no compositor, no PipeWire:
#  - tests/preview/test_layout.py and tests/preview/test_ir.py (Python
#    only: sizes, node name rule, exit codes, the launcher's FIFO, the
#    infrared view on fake devices, the yield to face unlock);
#  - the stream with GStreamer's test pattern (--source test --no-window):
#    N frames, the fallback restart on a settings change, the live case,
#    one instance, the anchor, SIGTERM, native and reduced chains, sizes
#    and holders from a saved pw-dump. Each case reads the program's lines
#    as they come (a coprocess) and acts on « playing »: no sleep, no
#    timer. Skipped, and said, when GStreamer's Python bindings are missing;
#  - the launcher with a fake pw-dump and a fake hyprctl first in PATH:
#    the exit codes the Camera page words, 0, 1, 2, 3, 5, 6 and 7 (2 is the
#    usage error, 7 is Hyprland refusing: hyprctl exits 0 and answers
#    something else than « ok »; the page lists exactly these codes), and
#    the second lane (a node libcamera serves, taken when the stack has none).
#
# Run: bash tests/preview.sh [work-dir]
#   work-dir: an existing folder the test writes into, and leaves. Without
#   it, a new folder under $TMPDIR (/tmp when unset), removed at the end
#   unless HYPRNUX_TEST_KEEP=1.
#
# Ported from hyprnux-camera-tuning's tests/test-camera-preview.sh
# (823fea4ec) and the gst-launch preview's test of 20261120.

set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BIN=$here/../packaging/preview/hyprnux-camera-stack-preview
BIN=$(cd "$(dirname "$BIN")" && pwd)/$(basename "$BIN")
[[ -x $BIN ]] || {
    echo "not executable: $BIN" >&2
    exit 2
}

if [[ -n ${1:-} ]]; then
    [[ -d $1 ]] || { echo "no such folder: $1" >&2; exit 2; }
    W=$(cd "$1" && pwd)
    own=0
else
    W=$(mktemp -d "${TMPDIR:-/tmp}/preview-test.XXXXXX")
    own=1
fi
spawned=$W/spawned.pids
: >"$spawned"

cleanup() {
    # Stop a window a failed case may have left (our own processes only).
    local pid
    while read -r pid; do
        [[ $pid =~ ^[0-9]+$ ]] || continue
        if [[ -r /proc/$pid/cmdline ]] && tr '\0' ' ' <"/proc/$pid/cmdline" | grep -qF -- "$BIN"; then
            kill -TERM "$pid" 2>/dev/null || true
        fi
    done <"$spawned"
    if ((own)); then
        if [[ ${HYPRNUX_TEST_KEEP:-0} != 1 ]]; then
            rm -rf -- "$W"
        else
            echo "kept: $W"
        fi
    fi
}
trap cleanup EXIT

LOCK=$W/preview.lock
pass=0 fail=0 skip=0
ok() { if eval "$2"; then echo "ok   $1"; pass=$((pass + 1)); else echo "FAIL $1  ($2)"; fail=$((fail + 1)); fi; }
skipped() { echo "skip $1"; skip=$((skip + 1)); }

echo "== syntax and help"
ok "python parses" "python3 -I -B -c 'import ast,sys; ast.parse(open(sys.argv[1]).read())' '$BIN'"
ok "--help" "python3 -I -B '$BIN' --help >/dev/null"
ok "--window needs an anchor" "! python3 -I -B '$BIN' --window --source test --lock '$LOCK' 2>/dev/null"
for bad_target in 'bad name' 'a;b' 'x]y' "q'x" 'a/b' '-x' 'libcamera_input.x y'; do
    rc=0
    python3 -I -B "$BIN" --no-window --source test --lock "$LOCK" "--target=$bad_target" >/dev/null 2>&1 || rc=$?
    ok "a --target that follows neither rule ($bad_target): usage, rc 2" "[[ $rc -eq 2 ]]"
done

echo "== Python tests (no GStreamer, no GTK, no device)"
mkdir -p "$W/layout" "$W/ir"
python3 -I -B "$here/preview/test_layout.py" "$BIN" "$W/layout" --write-dump "$W/pw-dump-held.json" \
    >|"$W/layout.txt" 2>&1 || true
sed 's/^/  | /' "$W/layout.txt" | grep -v '^  | ok ' || true
ok "layout tests: $(tail -1 "$W/layout.txt")" "[[ \$(tail -1 '$W/layout.txt') == *' fail=0' ]]"
python3 -I -B "$here/preview/test_ir.py" "$BIN" "$W/ir" >|"$W/ir.txt" 2>&1 || true
sed 's/^/  | /' "$W/ir.txt" | grep -v '^  | PASS ' || true
ok "infrared tests: $(tail -1 "$W/ir.txt")" "[[ \$(tail -1 '$W/ir.txt') == *' fail=0' ]]"

# The dumps: one with a reader at 1280x720, one free, one where the relay
# says the service applies settings live.
jq '[.[] | select(.type != "PipeWire:Interface:Link")]' "$W/pw-dump-held.json" >|"$W/pw-dump-free.json"
LIVE=$W/pw-dump-held.json.live.json
CAMT=hyprnux-camera.test-colour
CONF=$W/conf/config.toml

# run_case <action on first « playing »> <program args…>
# Sets: out (all lines), stats (the stats line), rc.
run_case() {
    local act=$1 line acted=
    shift
    out= stats=
    # The coprocess must not hold the test anchor's pipe open.
    coproc PV { if [[ -n ${anchor_fd:-} ]]; then exec {anchor_fd}>&-; fi; exec python3 -I -B "$BIN" --no-window --source test --lock "$LOCK" "$@" 2>&1; }
    pv_pid=$PV_PID
    exec {pv_out}<&"${PV[0]}"
    while IFS= read -r -u "$pv_out" line; do
        out+="$line"$'\n'
        echo "  | $line"
        case $line in
            playing) [[ -n $acted ]] || { acted=1; eval "$act"; } ;;
            stats*) stats=$line ;;
        esac
    done
    exec {pv_out}<&-
    set +e; wait "$pv_pid"; rc=$?; set -e
}

field() { sed -n "s/.* $1=\([^ ]*\).*/\1/p" <<<"$stats"; }

# The launcher's world: a fake pw-dump and a fake hyprctl first in PATH.
fakebin=$W/bin
mkdir -p "$fakebin" "$W/run" "$W/home"
chmod 700 "$W/run"
cat >"$fakebin/pw-dump" <<'EOF'
#!/usr/bin/bash
[[ -z ${FAKE_PW_FAIL:-} ]] || exit 1
cat -- "$FAKE_PW_DUMP"
EOF
# hyprctl: clients and monitors as JSON (FAKE_HYPR_MONITORS names a file
# that replaces the monitors); eval records the line, then, by
# FAKE_HYPR_MODE: run (prints « ok » as Hyprland does; the window, without a
# display: --no-window, the test pattern, 30 frames; its pid recorded),
# silent (prints « ok », opens the window's FIFO and closes it without a
# word), fail (rc 1), rejected (prints « invalid command », rc 0: hyprctl
# exits 0 even when Hyprland refuses).
cat >"$fakebin/hyprctl" <<'EOF'
#!/usr/bin/bash
case "$1 ${2:-}" in
    "clients -j") echo '[]' ;;
    "monitors -j")
        if [[ -n ${FAKE_HYPR_MONITORS:-} ]]; then
            cat -- "$FAKE_HYPR_MONITORS"
        else
            echo '[{"id":0,"name":"eDP-1","width":1920,"height":1200,"scale":1,"transform":0,"focused":true,"reserved":[0,30,0,0],"activeWorkspace":{"id":5,"name":"5"}}]'
        fi
        ;;
    eval*)
        printf '%s\n' "$2" >>"$FAKE_HYPR_LOG"
        [[ ${FAKE_HYPR_MODE:-run} != fail ]] || exit 1
        if [[ ${FAKE_HYPR_MODE:-run} == rejected ]]; then
            echo 'invalid command'
            exit 0
        fi
        echo ok
        cmd=${2#*] }
        cmd=${cmd%\')}
        read -r -a words <<<"$cmd"
        ready=
        for ((i = 0; i < ${#words[@]}; i++)); do
            case ${words[i]} in
                --window) words[i]=--no-window ;;
                --source) words[i + 1]=test ;;
                --ready) ready=${words[i + 1]} ;;
            esac
        done
        if [[ ${FAKE_HYPR_MODE:-run} == silent ]]; then
            exec {w}>"$ready"
            exec {w}>&-
            exit 0
        fi
        "${words[@]}" --frames 30 >>"$FAKE_HYPR_LOG.window" 2>&1 </dev/null &
        echo "$!" >>"$FAKE_SPAWNED"
        ;;
    *) exit 1 ;;
esac
EOF
chmod +x "$fakebin/pw-dump" "$fakebin/hyprctl"

# launch [VAR=value ...]: the launcher as Settings runs it (cleaned
# environment); sets rc, lout.
launch() {
    rc=0
    lout=$(env -i HOME="$W/home" XDG_RUNTIME_DIR="$W/run" WAYLAND_DISPLAY=wayland-test \
        HYPRLAND_INSTANCE_SIGNATURE=test LC_ALL=C PATH="$fakebin:/usr/bin" \
        FAKE_PW_DUMP="$W/pw-dump-free.json" FAKE_HYPR_LOG="$W/hypr.log" FAKE_SPAWNED="$spawned" \
        "$@" "$BIN" 2>&1) || rc=$?
}
RLOCK=$W/run/hyprnux-camera-stack-preview.lock

echo "== launcher: exit codes of the Camera page"
launch WAYLAND_DISPLAY=
ok "no Wayland session: rc 3" "[[ $rc -eq 3 ]]"
launch HYPRLAND_INSTANCE_SIGNATURE=
ok "no Hyprland: rc 3" "[[ $rc -eq 3 ]]"
printf '[{"type":"PipeWire:Interface:Node","id":3,"info":{"props":{"node.name":"other-camera.x","media.class":"Video/Source"}}}]\n' >|"$W/nocamera.json"
launch FAKE_PW_DUMP="$W/nocamera.json"
ok "no hyprnux-camera.* node: rc 5" "[[ $rc -eq 5 ]]"
launch FAKE_PW_FAIL=1
ok "pw-dump fails: rc 5" "[[ $rc -eq 5 ]]"
launch FAKE_HYPR_MODE=fail
ok "hyprctl eval exits non-zero: rc 7, no wait for the window" "[[ $rc -eq 7 ]]"
ok "the FIFO is gone after (eval fails)" "! compgen -G '$W/run/*.ready' >/dev/null"
: >"$W/hypr.log"
launch FAKE_HYPR_MODE=rejected
ok "hyprctl eval exits 0 but answers « invalid command »: rc 7" "[[ $rc -eq 7 ]]"
ok "the reply is quoted on one line" "[[ \$lout == *'invalid command'* && \$(grep -c . <<<\"\$lout\") -eq 1 ]]"
ok "the FIFO is gone after (eval rejected)" "! compgen -G '$W/run/*.ready' >/dev/null"
ok "the line was sent once, and no window was started" "[[ \$(grep -c . '$W/hypr.log') -eq 1 && ! -s '$W/hypr.log.window' ]]"
launch FAKE_HYPR_MODE=silent
ok "the window dies without a word: rc 1" "[[ $rc -eq 1 ]]"
ok "the FIFO is gone after" "! compgen -G '$W/run/*.ready' >/dev/null"

# launch_print <pw-dump> [args]: the launcher's --print against a dump; sets rc, lout.
launch_print() {
    rc=0
    lout=$(env -i HOME="$W/home" XDG_RUNTIME_DIR="$W/run" WAYLAND_DISPLAY=wayland-test HYPRLAND_INSTANCE_SIGNATURE=test \
        LC_ALL=C PATH="$fakebin:/usr/bin" FAKE_PW_DUMP="$1" FAKE_HYPR_LOG="$W/hypr-print.log" \
        FAKE_SPAWNED="$spawned" "$BIN" --print "${@:2}" 2>&1) || rc=$?
}
LIBONLY=$W/pw-dump-held.json.libcamera.json
LANES=$W/pw-dump-held.json.lanes.json
LIBNODE=libcamera_input.pci-0000_00_05.0
echo "== launcher: the second lane (a node libcamera serves)"
launch_print "$LIBONLY"
ok "libcamera only: rc 0, the eval line names it with --target" \
    "[[ $rc -eq 0 && \$lout == *'hyprctl eval'* && \$lout == *'--target $LIBNODE'* && \$lout == *'size=1920x1080'* ]]"
launch_print "$LIBONLY" --target "$LIBNODE"
ok "libcamera only, --target given: accepted, same line" "[[ $rc -eq 0 && \$lout == *'--target $LIBNODE'* ]]"
launch_print "$LANES"
ok "the stack's node and libcamera's: rc 0, the stack's node is taken (no --target, no libcamera)" \
    "[[ $rc -eq 0 && \$lout == *'hyprctl eval'* && \$lout != *--target* && \$lout != *libcamera_input* ]]"
launch_print "$LANES" --target "$LIBNODE"
ok "the stack's node and libcamera's, --target libcamera's: the stack wins (no --target, no libcamera, said)" \
    "[[ $rc -eq 0 && \$lout == *'hyprctl eval'* && \$lout != *--target* && \$lout != *libcamera_input* && \$lout == *'is used instead'* ]]"
WEBCAM=$W/pw-dump-held.json.webcam.json
launch_print "$WEBCAM"
ok "a USB webcam alone: rc 5" "[[ $rc -eq 5 ]]"
launch_print "$WEBCAM" --target v4l2_input.pci-0000_00_14.0-usb-0_5_1.0
ok "a USB webcam alone, --target that webcam: rc 5, never opened" "[[ $rc -eq 5 ]]"
launch_print "$LIBONLY" --target libcamera_input.absent
ok "a libcamera --target absent from the dump: rc 5" "[[ $rc -eq 5 ]]"
launch_print "$W/pw-dump-free.json"
ok "the stack's node alone: no --target in the eval line (as before)" \
    "[[ $rc -eq 0 && \$lout == *'hyprctl eval'* && \$lout != *--target* ]]"
launch FAKE_PW_DUMP="$W/nocamera.json"
ok "no node of either lane: rc 5" "[[ $rc -eq 5 ]]"

have_gst=1
probe=$(python3 -I -B "$BIN" --no-window --source test --frames 1 --no-anchor --watch "$CONF" --lock "$LOCK" 2>&1) || have_gst=0
if ((!have_gst)); then
    echo "  | $(tail -1 <<<"$probe")"
fi

if ((have_gst)); then
    : >"$W/hypr.log"
    launch
    lwin=$(tail -1 "$spawned")
    [[ -n $lwin ]] && tail --pid="$lwin" -f /dev/null
    ok "launcher, the window shows: rc 0, « started »" "[[ $rc -eq 0 && \$lout == *started* ]]"
    ok "Hyprland asked: floating, sized, centred, no focus, on the same workspace" \
        "grep -q '\\[workspace 5 silent; float; size [0-9]* [0-9]*; move [0-9]* [0-9]*; no_initial_focus\\] .*--window --no-anchor --source camera' '$W/hypr.log'"
    ok "the window started at the relay's best size" "grep -q -- '--size 1920x1080' '$W/hypr.log' && grep -q '^stats frames=30 .*reason=30_frames' '$W/hypr.log.window'"
    ok "the window's lock and FIFO in \$XDG_RUNTIME_DIR" "grep -q -- '--lock $RLOCK ' '$W/hypr.log' && grep -q -- '--ready $W/run/hyprnux-camera-stack-preview\\.[0-9]*\\.ready' '$W/hypr.log' && ! compgen -G '$W/run/*.ready' >/dev/null"
    ok "the stack's node: the window watches config.toml" "grep -q '^watching ' '$W/hypr.log.window'"
    # The second lane: only a libcamera node. The window is told the node,
    # and does not watch config.toml (the stack's settings do not act on it).
    : >"$W/hypr.log"
    : >"$W/hypr.log.window"
    launch FAKE_PW_DUMP="$LIBONLY"
    lwin=$(tail -1 "$spawned")
    [[ -n $lwin ]] && tail --pid="$lwin" -f /dev/null
    ok "libcamera only: rc 0, « started »" "[[ $rc -eq 0 && \$lout == *started* ]]"
    ok "libcamera only: the eval line carries --target $LIBNODE" "grep -q -- '--target $LIBNODE' '$W/hypr.log'"
    ok "libcamera only: the window ran its frames, did not watch config.toml" \
        "grep -q '^stats frames=30 ' '$W/hypr.log.window' && ! grep -q '^watching ' '$W/hypr.log.window'"
    ok "libcamera only: the FIFO is gone" "! compgen -G '$W/run/*.ready' >/dev/null"
else
    skipped "launcher, the window shows (no GStreamer Python bindings)"
    skipped "libcamera only: the window shows (no GStreamer Python bindings)"
fi

if ((have_gst)); then
    echo "== N frames, then the end; a rename into the folder restarts the stream (no live settings); one instance"
    mkdir -p "$W/conf"
    printf 'saturation = 1.3\n' >|"$CONF"
    second= lrc=
    rename_conf() {
        printf 'saturation = 1\n' >|"$W/conf/.config.toml.new"
        mv -f "$W/conf/.config.toml.new" "$CONF"
        local r=0
        second=$(python3 -I -B "$BIN" --no-window --source test --lock "$LOCK" --frames 5 --no-anchor 2>&1) || r=$?
        second="$second rc=$r"
    }
    run_case rename_conf --frames 90 --no-anchor --watch "$CONF"
    ok "rc 0" "[[ $rc -eq 0 ]]"
    ok "90 frames" "[[ $(field frames) -eq 90 ]]"
    ok "one restart" "[[ $(field restarts) -eq 1 && $(field live) -eq 0 ]]"
    ok "reason: N frames" "[[ $(field reason) == 90_frames ]]"
    ok "second instance refused: rc 6" "[[ \$second == 'already open rc=6' ]]"

    echo "== the relay says settings apply live: no restart"
    run_case rename_conf --frames 90 --no-anchor --watch "$CONF" --pw-dump "$LIVE" --target "$CAMT"
    ok "rc 0, no restart, one live change" "[[ $rc -eq 0 && $(field restarts) -eq 0 && $(field live) -eq 1 ]]"
    ok "said" "grep -qx 'settings applied live (1)' <<<\"\$out\""

    echo "== the launcher while a preview is open: rc 6"
    launch_open() { launch; lrc=$rc; }
    run_case launch_open --frames 90 --no-anchor --watch "$CONF" --lock "$RLOCK"
    ok "rc 6, « already open »" "[[ $lrc -eq 6 ]] && grep -qx 'already open' <<<\"\$lout\""

    echo "== the settings folder does not exist yet: made, then written"
    make_folder() { mkdir -p "$W/later/camera"; printf 'denoise = true\n' >|"$W/later/camera/config.toml"; }
    run_case make_folder --frames 90 --no-anchor --watch "$W/later/camera/config.toml"
    ok "rc 0" "[[ $rc -eq 0 ]]"
    ok "restart after the folder appeared" "[[ $(field restarts) -ge 1 ]]"

    echo "== Settings goes away: the preview stops"
    exec {anchor_fd}> >(exec cat >/dev/null)
    anchor_pid=$!
    drop_anchor() { exec {anchor_fd}>&-; anchor_fd=; }
    # --frames 600: a bound, so a broken case ends alone.
    run_case drop_anchor --frames 600 --anchor-pid "$anchor_pid" --watch "$CONF"
    ok "rc 0" "[[ $rc -eq 0 ]]"
    ok "reason: settings gone" "[[ $(field reason) == settings_gone ]]"
    ok "stream stopped" "grep -qx 'stream stopped' <<<\"\$out\""

    echo "== SIGTERM: clean end"
    term_self() {
        # Only our own coprocess, checked by its command line first.
        if tr '\0' ' ' </proc/"$pv_pid"/cmdline | grep -q -- "$BIN --no-window --source test --lock $LOCK"; then
            kill -TERM "$pv_pid"
        fi
    }
    run_case term_self --frames 600 --no-anchor --watch "$CONF"
    ok "rc 0" "[[ $rc -eq 0 ]]"
    ok "reason: signal 15" "[[ $(field reason) == signal_15 ]]"

    echo "== native pixels: no scaling element between the source and the sink"
    run_case : --frames 30 --no-anchor --watch "$CONF" --size 1920x1080
    ok "rc 0" "[[ $rc -eq 0 ]]"
    ok "chain without scaler" "[[ $(field chain) == videotestsrc,capsfilter,queue,appsink ]]"
    ok "size 1920x1080 shown 1920x1080, native" "[[ $(field size) == 1920x1080 && $(field shown) == 1920x1080 && $(field mode) == native ]]"
    ok "30 frames" "[[ $(field frames) -eq 30 ]]"

    echo "== fractional scale 1.5: 1366x768 still native"
    run_case : --frames 10 --no-anchor --watch "$CONF" --size 1366x768 --scale 1.5 --space 2560x1600
    ok "native 1366x768, no scaler" "[[ $(field mode) == native && $(field shown) == 1366x768 && $(field chain) != *scale* ]]"

    echo "== screen too small: one Lanczos pass, never enlarged"
    run_case : --frames 10 --no-anchor --watch "$CONF" --size 1920x1080 --space 800x500
    ok "reduced to 800x450" "[[ $(field mode) == reduced && $(field shown) == 800x450 && $(field size) == 1920x1080 ]]"
    ok "one videoscale" "[[ $(field chain) == videotestsrc,capsfilter,queue,videoscale,capsfilter,appsink ]]"

    echo "== sizes read from PipeWire's state (a saved pw-dump)"
    run_case : --frames 10 --no-anchor --watch "$CONF" --pw-dump "$W/pw-dump-free.json" --target "$CAMT"
    ok "29 sizes, largest first" "grep -q '^sizes 3840x2160 3200x2048 .* 1280x800 1280x720\$' <<<\"\$out\" && [[ \$(grep '^sizes ' <<<\"\$out\" | wc -w) -eq 30 ]]"
    ok "starts at 1920x1080" "[[ $(field size) == 1920x1080 && $(field mode) == native ]]"
    run_case : --frames 10 --no-anchor --watch "$CONF" --pw-dump "$W/pw-dump-held.json.relay.json" --target "$CAMT"
    ok "the Rust relay's 12 sizes, 3852x2176 first, opens at 1920x1080" "grep -qx 'sizes 3852x2176 3840x2160 1920x1080 1440x1080 1280x960 1280x720 1024x768 960x540 854x480 640x480 640x360 320x240' <<<\"\$out\" && [[ $(field size) == 1920x1080 && $(field mode) == native ]]"

    echo "== camera held by another application at 1280x720"
    run_case : --frames 10 --no-anchor --watch "$CONF" --pw-dump "$W/pw-dump-held.json" --target "$CAMT"
    ok "no size asked: opens at the held size" "[[ $rc -eq 0 && $(field size) == 1280x720 ]]"
    run_case : --frames 10 --no-anchor --watch "$CONF" --pw-dump "$W/pw-dump-held.json" --target "$CAMT" --size 1920x1080
    ok "another size: said, not silent" "grep -qx 'busy Firefox 1280x720' <<<\"\$out\""
    ok "rc 1, reason camera busy" "[[ $rc -eq 1 && $(field reason) == camera_busy ]]"
else
    skipped "test-pattern stream cases (no GStreamer Python bindings)"
fi

echo "== launcher --print: the Hyprland line, nothing run"
rc=0
lout=$(env -i HOME="$W/home" XDG_RUNTIME_DIR="$W/run" WAYLAND_DISPLAY=wayland-test HYPRLAND_INSTANCE_SIGNATURE=test \
    LC_ALL=C PATH="$fakebin:/usr/bin" FAKE_PW_DUMP="$W/pw-dump-free.json" FAKE_HYPR_LOG="$W/hypr-print.log" \
    FAKE_SPAWNED="$spawned" "$BIN" --print 2>&1) || rc=$?
ok "rc 0, one hyprctl eval line, no FIFO" "[[ $rc -eq 0 && \$lout == *'hyprctl eval'* && \$lout != *--ready* && ! -e '$W/hypr-print.log' ]]"

echo "== launcher --print: a named workspace whose name would break the Lua string"
# A named workspace (negative id) called « Bob's ]x »: its quote would end
# the Lua string and its bracket the rule list. The rule is left out.
printf '%s\n' '[{"id":0,"name":"eDP-1","width":1920,"height":1200,"scale":1,"transform":0,"focused":true,"reserved":[0,30,0,0],"activeWorkspace":{"id":-98,"name":"Bob'"'"'s ]x"}}]' >|"$W/monitors-named.json"
rc=0
lout=$(env -i HOME="$W/home" XDG_RUNTIME_DIR="$W/run" WAYLAND_DISPLAY=wayland-test HYPRLAND_INSTANCE_SIGNATURE=test \
    LC_ALL=C PATH="$fakebin:/usr/bin" FAKE_PW_DUMP="$W/pw-dump-free.json" FAKE_HYPR_LOG="$W/hypr-print.log" \
    FAKE_HYPR_MONITORS="$W/monitors-named.json" FAKE_SPAWNED="$spawned" "$BIN" --print 2>&1) || rc=$?
ok "unsafe workspace name: rc 0, no workspace rule, the name nowhere in the Lua line" \
    "[[ $rc -eq 0 && \$lout == *\"exec_cmd('[float; size \"* && \$lout != *'workspace Bob'* && \$lout == *'no workspace rule'* ]] && ! grep -q 'hyprctl eval.*Bob' <<<\"\$lout\""

echo "pass=$pass fail=$fail skip=$skip"
((fail == 0))
