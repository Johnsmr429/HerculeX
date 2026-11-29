#include "../atlas_blend.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <stdio.h>

static bool succeeded(cudaError_t status) {
    if (status == cudaSuccess)
        return true;
    fprintf(stderr, "Atlas blend: %s\n", cudaGetErrorString(status));
    return false;
}

static __global__ void blend(HxAtlasBlend b, const HxAtlasTile *tiles, int count) {
    __shared__ unsigned masks[8];
    int lane = threadIdx.x, warp = threadIdx.y, tid = 32 * warp + lane;
    int x0 = 32 * blockIdx.x, y0 = 8 * blockIdx.y, z0 = 4 * blockIdx.z;
    int x = x0 + lane, y = y0 + warp;
    __half total[4], weight[4];
    for (int i = 0; i < 4; i++)
        total[i] = weight[i] = __float2half_rn(0.0f);
    for (int start = 0; start < count; start += 256) {
        int i = start + tid;
        bool covers = false;
        if (i < count) {
            const HxAtlasTile &t = tiles[i];
            covers = t.first[0] < z0 + 4 && t.first[0] + t.extent[0] > z0 && t.first[1] < y0 + 8 &&
                t.first[1] + t.extent[1] > y0 && t.first[2] < x0 + 32 &&
                t.first[2] + t.extent[2] > x0;
        }
        unsigned bits = __ballot_sync(0xffffffffu, covers);
        if (!lane)
            masks[warp] = bits;
        __syncthreads();
        for (int group = 0; group < 8; group++) {
            for (unsigned hits = masks[group]; hits; hits &= hits - 1) {
                const HxAtlasTile &t = tiles[start + 32 * group + __ffs(hits) - 1];
                int dx = x - t.first[2], dy = y - t.first[1];
                if ((unsigned)dx >= (unsigned)t.extent[2] || (unsigned)dy >= (unsigned)t.extent[1])
                    continue;
                int64_t pixel = dy * t.row + dx;
                int64_t w = (int64_t)(dy + t.weight_first[1]) * b.tile + dx + t.weight_first[2];
                for (int dz = 0; dz < 4; dz++) {
                    int iz = z0 + dz - t.first[0];
                    if ((unsigned)iz < (unsigned)t.extent[0]) {
                        total[dz] = __hadd_rn(
                            total[dz], ((const __half *)t.weighted)[iz * t.plane + pixel]);
                        int64_t at = (int64_t)(iz + t.weight_first[0]) * b.tile * b.tile + w;
                        weight[dz] = __hadd_rn(weight[dz], ((const __half *)b.weights)[at]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (x >= b.shape[2] || y >= b.shape[1])
        return;
    int mx = min((b.origin[2] + x) / 16, b.mask_shape[2] - 1);
    int my = min((b.origin[1] + y) / 16, b.mask_shape[1] - 1);
    for (int dz = 0; dz < 4 && z0 + dz < b.shape[0]; dz++) {
        int z = z0 + dz, mz = min((b.origin[0] + z) / 16, b.mask_shape[0] - 1);
        float d = __half2float(weight[dz]);
        float v = __fdiv_rn(__half2float(total[dz]), d > 0 ? d : 1) * 255.0f;
        int64_t m = ((int64_t)mz * b.mask_shape[1] + my) * b.mask_shape[2] + mx;
        int64_t p = ((int64_t)z * b.shape[1] + y) * b.shape[2] + x;
        ((uint8_t *)b.output)[p] =
            ((const uint8_t *)b.mask)[m] ? __float2uint_rn(fminf(255, fmaxf(0, v))) : 0;
    }
}

extern "C" int hx_atlas_blend(
    const HxAtlasBlend *b, const HxAtlasTile *tiles, int count, void *queue) {
    if (!b || !b->weights || !b->mask || !b->output || count < 0 || count > INT_MAX - 256 ||
        (count && !tiles) || b->tile <= 0 || b->tile > 1024)
        return -1;
    for (int k = 0; k < 3; k++)
        if (b->origin[k] < 0 || b->shape[k] <= 0 || b->shape[k] > 65535 || b->mask_shape[k] < 1 ||
            b->mask_shape[k] > (1 << 20) || b->origin[k] > INT_MAX - b->shape[k])
            return -1;
    for (int i = 0; i < count; i++) {
        const HxAtlasTile &t = tiles[i];
        if (!t.weighted || t.row < 1 || t.plane < 1 || t.row > INT64_MAX / (2 * b->tile) ||
            t.plane > INT64_MAX / (2 * b->tile))
            return -1;
        for (int k = 0; k < 3; k++)
            if (t.extent[k] <= 0 || t.first[k] < 0 || t.first[k] > b->shape[k] - t.extent[k] ||
                t.weight_first[k] < 0 || t.weight_first[k] > b->tile - t.extent[k])
                return -1;
        if ((t.extent[1] > 1 && t.row < t.extent[2]) ||
            (t.extent[0] > 1 && t.plane < (t.extent[1] - 1) * t.row + t.extent[2]))
            return -1;
    }
    cudaStream_t stream = (cudaStream_t)queue;
    HxAtlasTile *device = nullptr;
    size_t bytes = (size_t)count * sizeof(*tiles);
    if (bytes && !succeeded(cudaMallocAsync(&device, bytes, stream)))
        return -1;
    bool ok =
        !bytes || succeeded(cudaMemcpyAsync(device, tiles, bytes, cudaMemcpyHostToDevice, stream));
    if (ok) {
        dim3 blocks((b->shape[2] + 31) / 32, (b->shape[1] + 7) / 8, (b->shape[0] + 3) / 4);
        blend<<<blocks, dim3(32, 8), 0, stream>>>(*b, device, count);
        ok = succeeded(cudaGetLastError());
    }
    if (device && !succeeded(cudaFreeAsync(device, stream)))
        ok = false;
    return succeeded(cudaStreamSynchronize(stream)) && ok ? 0 : -1;
}
