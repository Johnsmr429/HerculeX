#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
model=$1
shift
bin=runtime/bin/$model-predict
library=$(./run.sh paths library)
mkdir -p runtime/bin
if [ "$model" = atlas ]; then
    [ "$(uname)" = Darwin ] || {
        echo "Use the Atlas streaming stage on CUDA." >&2
        exit 2
    }
    mlx=${HERCULEX_MLX_ROOT:-}
    if [ -z "$mlx" ]; then
        for candidate in runtime/mlx-sdk/lib/python*/site-packages/mlx; do
            [ ! -d "$candidate/include/mlx" ] || mlx=$PWD/$candidate
        done
    fi
    [ -d "$mlx/include/mlx" ] || {
        echo 'Set HERCULEX_MLX_ROOT to the MLX C++ SDK prefix.' >&2
        exit 2
    }
    sources=(unroll/atlas_apple/{net.cpp,predict.cpp})
    dependencies=("${sources[@]}" unroll/atlas_apple/net.h "$mlx/lib/libmlx.dylib")
    compiler=("${CXX:-c++}" -O3 -std=c++20 -fblocks -I"$mlx/include")
    libs=(-L"$mlx/lib" -lmlx "-Wl,-rpath,$mlx/lib")
    args=(--weights "${UNROLL_ATLAS_WEIGHTS:-$library/weights/atlas/atlas-mini-h-full.safetensors}" --rope "${UNROLL_ATLAS_ROPE:-$library/weights/atlas/atlas-mini-h-rope16.safetensors}")
else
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
fi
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
