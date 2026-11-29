#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
hx=$(cd "$here/.." && pwd)
usage() {
    printf '%s\n' 'Usage: ./run.sh unwrap [--mode level|m7|atlas] [--queue] [--from STAGE] [--rotate180] SCROLL[:SCAN] ...'
}
entry=$1
shift
mode=${UNROLL_MODE:-${UNROLL_PREDICTOR:-m7}}
if [ "${1:-}" = --mode ]; then
    [ "$#" -ge 2 ] || {
        usage >&2
        exit 2
    }
    mode=$2
    shift 2
fi
case "$mode" in
    atlas | atlas-mini-h) export UNROLL_MODE=atlas ;;
    level | m7) export UNROLL_MODE=$mode ;;
    *)
        echo "Unknown Trace mode: $mode (level, m7, atlas)" >&2
        exit 2
        ;;
esac
unset UNROLL_PREDICTOR
if [ "$entry" != unwrap ]; then exec "$here/pipeline.sh" "$@"; fi
stage=all
options=()
specs=()
scheduler=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        -h | --help)
            usage
            exit 0
            ;;
        --queue) stage=queue ;;
        --reads-per-gpu)
            [ "$UNROLL_MODE" = level ] && [ "$#" -ge 2 ] || {
                usage >&2
                exit 2
            }
            scheduler=("$1" "$2")
            shift
            ;;
        --rotate180) options+=("$1") ;;
        --from)
            if [ "$#" -lt 2 ]; then
                usage >&2
                exit 2
            fi
            options+=("$1" "$2")
            shift
            ;;
        *)
            if [[ ! "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*(:[A-Za-z0-9][A-Za-z0-9_.-]*)?$ ]]; then
                printf 'Invalid scroll selection: %s\n' "$1" >&2
                usage >&2
                exit 2
            fi
            specs+=("$1")
            ;;
    esac
    shift
done
if [ "${#specs[@]}" -eq 0 ]; then
    usage >&2
    exit 2
fi
cd "$hx"
if [ "$UNROLL_MODE" = level ] && { [ "$stage" = queue ] || [ "$(uname)" != Darwin ]; } && [ "${#options[@]}" -eq 0 ]; then
    export HERCULEX_INK_MODEL=${UNROLL_INK:-${HERCULEX_INK_MODEL:-reader-v3}}
    exec ./run.sh unroll.level_schedule "${specs[@]}" ${scheduler[@]+"${scheduler[@]}"}
fi
[ "${#scheduler[@]}" -eq 0 ] || {
    usage >&2
    exit 2
}
for spec in "${specs[@]}"; do
    scroll=${spec%%:*}
    if [ "$scroll" != "$spec" ]; then
        scan=${spec#*:}
    else
        read -r held scan < <(./run.sh scans.catalog.scan_choice chosen "$scroll")
        if [ "$held" != "$scroll" ] || [ -z "$scan" ]; then
            printf '%s: no scan chosen\n' "$scroll" >&2
            exit 1
        fi
    fi
    "$here/pipeline.sh" "$scroll" "$scan" "$stage" ${options[@]+"${options[@]}"}
done
