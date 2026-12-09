#!/usr/bin/env bash
# The licence gate of the camera stack's dependencies.
#
# Every package of the resolved graph (normal and build dependencies, from
# Cargo.lock, offline) must carry a licence expression whose every term is in
# ALLOWED, or be one of the EXCEPTIONS below with its written reason. Our own
# crates must carry the licence their Cargo.toml promises. Exit 0 when every
# package passes, 1 otherwise; nothing is fetched.
#
# usage: scripts/check-deps.sh
set -euo pipefail

workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Permissive licences compatible with shipping the binaries under GPL-3.0 and
# the libraries under MIT OR Apache-2.0.
ALLOWED=(
    "MIT"
    "Apache-2.0"
    "Apache-2.0 WITH LLVM-exception"
    "Unicode-3.0"
    "BSD-2-Clause"
    "BSD-3-Clause"
)

# Packages allowed with another licence, and why.
declare -A EXCEPTIONS=(
    # Loads libvulkan at run time (ash's `loaded` feature). ISC is a
    # permissive licence equivalent to MIT.
    ["libloading"]="ISC"
    # Hasher of naga's hash maps, at build time only (WGSL compilation). Zlib
    # is permissive; nothing of it ships in the binaries.
    ["foldhash"]="Zlib"
    # Hexadecimal float parsing in naga's WGSL front end, at build time only.
    # CC0-1.0 is a public-domain dedication.
    ["hexf-parse"]="CC0-1.0"
    # The daemon's and the relay's file watches (inotify, never polling),
    # kept as the design's "License choices" default ("the inotify crate
    # 0.11.5, with its written reason"): ISC is a permissive licence
    # equivalent to MIT; the alternative is inotify through rustix.
    ["inotify"]="ISC"
    ["inotify-sys"]="ISC"
)

check_dep_log_error() {
    printf 'FAIL %s\n' "$*" >&2
}

# "Apache-2.0/MIT" is the old cargo spelling of "Apache-2.0 OR MIT".
check_dep_terms() {
    local expression="$1"
    expression="${expression//\//' OR '}"
    expression="${expression//(/}"
    expression="${expression//)/}"
    local rest="$expression" term
    while [[ -n "$rest" ]]; do
        if [[ "$rest" == *" OR "* ]]; then
            term="${rest%%" OR "*}"
            rest="${rest#*" OR "}"
        elif [[ "$rest" == *" AND "* ]]; then
            term="${rest%%" AND "*}"
            rest="${rest#*" AND "}"
        else
            term="$rest"
            rest=""
        fi
        printf '%s\n' "$term"
    done
}

# An expression passes when, for OR, one alternative is allowed, and for AND
# every term is; the expressions in this graph use one operator at most.
check_dep_allowed() {
    local expression="$1" term allowed
    local any=1 all=0
    while IFS= read -r term; do
        allowed=1
        for candidate in "${ALLOWED[@]}"; do
            [[ "$term" == "$candidate" ]] && allowed=0
        done
        if [[ $allowed -eq 0 ]]; then any=0; else all=1; fi
    done < <(check_dep_terms "$expression")
    if [[ "$expression" == *" AND "* ]]; then
        return $all
    fi
    return $any
}

main() {
    local metadata failures=0 count=0
    metadata="$(cargo metadata --offline --frozen --format-version 1 \
        --manifest-path "$workspace/Cargo.toml")"
    while IFS=$'\t' read -r name version license source; do
        count=$((count + 1))
        if [[ "$source" == "null" ]]; then
            # One of ours: the expression its manifest states.
            case "$name" in
                hyprnux-camera-stack | hyprnux-camera-stack-relay | hyprnux-camera-stack-tool)
                    expected="GPL-3.0-or-later" ;;
                *) expected="MIT OR Apache-2.0" ;;
            esac
            if [[ "$license" != "$expected" ]]; then
                check_dep_log_error "$name $version: licence '$license', expected '$expected'"
                failures=$((failures + 1))
            fi
            continue
        fi
        if [[ -n "${EXCEPTIONS[$name]:-}" ]]; then
            if [[ "$license" != "${EXCEPTIONS[$name]}" ]]; then
                check_dep_log_error "$name $version: licence '$license', the exception covers '${EXCEPTIONS[$name]}'"
                failures=$((failures + 1))
            fi
            continue
        fi
        if [[ "$license" == "null" ]] || ! check_dep_allowed "$license"; then
            check_dep_log_error "$name $version: licence '$license' is not allowed"
            failures=$((failures + 1))
        fi
    done < <(jq -r '.packages[] | [.name, .version, (.license // "null"), (.source // "null")] | @tsv' <<<"$metadata")
    if [[ $failures -ne 0 ]]; then
        printf 'check-deps: %d of %d packages fail\n' "$failures" "$count" >&2
        return 1
    fi
    printf 'check-deps: %d packages pass\n' "$count"
}

main "$@"
