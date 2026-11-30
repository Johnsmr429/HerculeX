#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/studio_cuda}
nvcc=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
root=$(cd "$here/../../.." && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/herculex-studio.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
arch=()
while IFS= read -r target; do arch+=("$target"); done < <(sh "$root/runner/compiler_cuda/targets.sh" "$nvcc")
[ "${#arch[@]}" -gt 0 ] || {
    echo "build.sh: the CUDA compiler has no supported target" >&2
    exit 1
}
cc -std=c11 -O3 -Wall -Wextra -c "$here/studio_safetensors.c" -o "$work/studio_safetensors.o"
cc -std=c11 -O3 -Wall -Wextra -c "$here/studio_cuda.c" -o "$work/studio_cuda.o"
"$nvcc" "${arch[@]}" -O3 -std=c++17 -lineinfo --use_fast_math -c "$here/studio_kernels.cu" -o "$work/studio_kernels.o"
"$nvcc" -O3 "$work/studio_safetensors.o" "$work/studio_cuda.o" "$work/studio_kernels.o" -lm -o "$out"
printf 'built %s\n' "$out"
