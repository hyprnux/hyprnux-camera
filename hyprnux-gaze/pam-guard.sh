#!/bin/bash
# pam-guard.sh <root>: fails when pam_gaze or pam_u2f can run in the sudo,
# polkit-1, su, login or system-auth PAM service of the tree at <root>,
# written there or reached through include, substack or @include (both
# /etc/pam.d and /usr/lib/pam.d, comments skipped). A face or a key never
# replaces the password for these services.
set -euo pipefail

root=${1:?usage: pam-guard.sh <root>}
bad=0

# _service_file <name>: the file PAM reads for that service.
_service_file() {
    local dir
    for dir in "$root/etc/pam.d" "$root/usr/lib/pam.d"; do
        [[ -f $dir/$1 ]] && { printf '%s\n' "$dir/$1"; return 0; }
    done
    return 1
}

# _scan <guarded service> <service> <seen...>
_scan() {
    local guarded=$1 service=$2 file line target
    shift 2
    file=$(_service_file "$service") || return 0
    while IFS= read -r line; do
        line=${line%%#*}
        [[ $line =~ [^[:space:]] ]] || continue
        # Any module named pam_gaze* or pam_u2f*, by name or by path.
        if [[ $line =~ (^|[[:space:]/])(pam_(gaze|u2f)[A-Za-z0-9_]*)(\.so)?([[:space:]]|$) ]]; then
            printf 'pam-guard: %s reaches %s through %s\n' \
                "$guarded" "${BASH_REMATCH[2]}" "${file#"$root"}" >&2
            bad=1
        fi
        target=
        if [[ $line =~ ^[[:space:]]*@include[[:space:]]+([^[:space:]]+) ]]; then
            target=${BASH_REMATCH[1]}
        elif [[ $line =~ ^[[:space:]]*-?[a-z]+[[:space:]]+(include|substack)[[:space:]]+([^[:space:]]+) ]]; then
            target=${BASH_REMATCH[2]}
        fi
        if [[ -n $target && " $* " != *" $target "* ]]; then
            _scan "$guarded" "$target" "$@" "$target"
        fi
    done < "$file"
}

for service in sudo polkit-1 su login system-auth; do
    _scan "$service" "$service" "$service"
done
exit "$bad"
