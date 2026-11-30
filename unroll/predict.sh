#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
model=$1
shift
if [ "$model" != m7 ]; then
    echo 'predict.sh only builds m7' >&2
    exit 2
fi
bin=runtime/bin/$model-predict
library=$(./run.sh paths library)
mkdir -p runtime/bin
read -r -a json_inc <<<"$(pkg-config --cflags json-c libcrypto)"
read -r -a libs <<<"$(pkg-config --libs json-c libcrypto)"
if [ "$(uname)" = Darwin ]; then
    sources=(unroll/m7_apple/predict.m)
    compiler=("${CC:-cc}" -std=gnu11 -O2 -fobjc-arc "${json_inc[@]}")
    libs+=(-framework Foundation -framework Metal -framework MetalPerformanceShadersGraph)
else
    sources=(unroll/m7_cuda/predict.cu)
    compiler=(nvcc -O3 -std=c++17 "${json_inc[@]}")
    while IFS= read -r flag; do compiler+=("$flag"); done < <(sh runner/compiler_cuda/targets.sh nvcc)
    libs+=(-lcudnn -lcublas)
fi
dependencies=("${sources[@]}" unroll/m7.h)
args=(--spec "$library/weights/surface/m7.json" --weights "$library/weights/surface/m7.safetensors")
for dep in "${dependencies[@]}" unroll/volume_u8.h "$0"; do
    if [ ! -x "$bin" ] || [ "$dep" -nt "$bin" ]; then
        tmp=$(mktemp "$bin.XXXXXXXX")
        trap 'rm -f "$tmp"' EXIT
        "${compiler[@]}" "${sources[@]}" "${libs[@]}" -o "$tmp"
        chmod +x "$tmp"
        mv -f "$tmp" "$bin"
        break
    fi
done
exec "$bin" "${args[@]}" "$@"
