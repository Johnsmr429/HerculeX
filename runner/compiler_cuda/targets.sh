#!/bin/sh
set -eu
codes=$("$1" --list-gpu-code)
for sm in 80 86 89 120; do
    if printf '%s\n' "$codes" | grep -qx "sm_$sm"; then
        printf '%s\n' "-gencode=arch=compute_$sm,code=sm_$sm"
    fi
done
if printf '%s\n' "$codes" | grep -qx sm_75; then
    printf '%s\n' '-gencode=arch=compute_75,code=[sm_75,compute_75]'
fi
