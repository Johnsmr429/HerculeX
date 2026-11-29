#include "trace_backend.h"
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <stdio.h>
#include <stdlib.h>

namespace {
__device__ float score(HxSurfaceView v, int z, int y, int x) {
    float s = v.data[(size_t)z * v.plane + (size_t)y * v.row + x] * (1.f / 255);
    return s < .02f ? 0 : s;
}

__device__ float surface(HxEdgeTile t, HxSurfaceView v, float z, float y, float x) {
    x = fminf(fmaxf(x, 0), t.volume[2] - 1.0001f);
    y = fminf(fmaxf(y, 0), t.volume[1] - 1.0001f);
    z = fminf(fmaxf(z, 0), t.volume[0] - 1.0001f);
    int ix = (int)x, iy = (int)y, iz = (int)z;
    float fx = x - ix, fy = y - iy, fz = z - iz;
    int x1 = min(ix + 1, t.volume[2] - 1) - t.origin[2],
        y1 = min(iy + 1, t.volume[1] - 1) - t.origin[1],
        z1 = min(iz + 1, t.volume[0] - 1) - t.origin[0];
    ix -= t.origin[2];
    iy -= t.origin[1];
    iz -= t.origin[0];
    float a = score(v, iz, iy, ix) * (1 - fx) + score(v, iz, iy, x1) * fx;
    float b = score(v, iz, y1, ix) * (1 - fx) + score(v, iz, y1, x1) * fx;
    float c = score(v, z1, iy, ix) * (1 - fx) + score(v, z1, iy, x1) * fx;
    float d = score(v, z1, y1, ix) * (1 - fx) + score(v, z1, y1, x1) * fx;
    return (a * (1 - fy) + b * fy) * (1 - fz) + (c * (1 - fy) + d * fy) * fz;
}

__device__ float weight(HxEdgeTile t, HxSurfaceView view, const Surfel &u, const Surfel &v) {
    float ca = u.nx * v.nx + u.ny * v.ny + u.nz * v.nz;
    if (ca < .85f)
        return -1;
    float vx = v.x - u.x, vy = v.y - u.y, vz = v.z - u.z;
    float nx = u.nx + v.nx, ny = u.ny + v.ny, nz = u.nz + v.nz;
    float norm = sqrtf(nx * nx + ny * ny + nz * nz) + 1e-6f;
    nx /= norm;
    ny /= norm;
    nz /= norm;
    float dn = fabsf(vx * nx + vy * ny + vz * nz);
    float dt = sqrtf(fmaxf(0, vx * vx + vy * vy + vz * vz - dn * dn));
    if (dt > 1.85f * t.stride || dt < .15f * t.stride || dn > fminf(2.4f, .35f * t.stride) ||
        dn > .28f * dt + .7f)
        return -1;
    float x = .5f * (u.x + v.x) - t.box[4], y = .5f * (u.y + v.y) - t.box[2],
          z = .5f * (u.z + v.z) - t.box[0];
    float mid = fmaxf(surface(t, view, z, y, x),
        fmaxf(surface(t, view, z + .75f * nz, y + .75f * ny, x + .75f * nx),
            surface(t, view, z - .75f * nz, y - .75f * ny, x - .75f * nx)));
    if (mid < .12f ||
        mid < .72f *
                fmaxf(surface(t, view, z + 2.2f * nz, y + 2.2f * ny, x + 2.2f * nx),
                    surface(t, view, z - 2.2f * nz, y - 2.2f * ny, x - 2.2f * nx)))
        return -1;
    float exponent = -.5f * (dn / 1.2f) * (dn / 1.2f);
    return sqrtf(fmaxf(0, fminf(u.score, v.score) * mid)) * ca * (float)exp((double)exponent);
}

__global__ void direct(HxEdgeTile t, HxSurfaceView v, const Surfel *s, const int *first,
    const int *base, int n, int64_t *counts, SEdge *edges) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int cell = s[i].cell, u = base[cell] + i - first[cell], nx = t.shape[2], ny = t.shape[1];
    int count = 0;
    if (u >= t.previous) {
        int x = cell % nx, y = cell / nx % ny, z = cell / (nx * ny);
        for (int dz = -1; dz <= 1; dz++)
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    if (x + dx < 0 || x + dx >= nx || y + dy < 0 || y + dy >= ny || z + dz < 0 ||
                        z + dz >= t.shape[0])
                        continue;
                    int near = ((z + dz) * ny + y + dy) * nx + x + dx;
                    if (near == cell)
                        continue;
                    for (int j = first[near]; j < first[near + 1]; j++) {
                        int other = base[near] + j - first[near];
                        if (other >= u)
                            continue;
                        float w = weight(t, v, s[i], s[j]);
                        if (w < 0)
                            continue;
                        if (edges)
                            edges[counts[i] + count] = {other, u, w, 0, 0};
                        count++;
                    }
                }
    }
    if (!edges)
        counts[i] = count;
}

struct Buffers {
    int *base = nullptr, *first = nullptr;
    int64_t *counts = nullptr;
    Surfel *points = nullptr;
    SEdge *edges = nullptr;
    void *scratch = nullptr;
    ~Buffers() {
        cudaFree(first);
        cudaFree(base);
        cudaFree(points);
        cudaFree(counts);
        cudaFree(edges);
        cudaFree(scratch);
    }
};
bool ok(cudaError_t e) {
    if (e == cudaSuccess)
        return true;
    fprintf(stderr, "direct edges: %s\n", cudaGetErrorString(e));
    return false;
}
}

extern "C" int hx_trace_device_edges(const HxEdgeTile *t, const HxSurfaceView *v,
    const Surfel *points, const int *first, const int *base, int n, SEdge **out, int64_t *added) {
    if (n <= 0) {
        *added = 0;
        return 0;
    }
    size_t cells = (size_t)t->shape[0] * t->shape[1] * t->shape[2];
    Buffers d;
    if (!ok(cudaMalloc(&d.base, cells * sizeof(int))) ||
        !ok(cudaMalloc(&d.first, (cells + 1) * sizeof(int))) ||
        !ok(cudaMalloc(&d.points, (size_t)n * sizeof(Surfel))) ||
        !ok(cudaMalloc(&d.counts, ((size_t)n + 1) * sizeof(int64_t))) ||
        !ok(cudaMemcpy(d.base, base, cells * sizeof(int), cudaMemcpyHostToDevice)) ||
        !ok(cudaMemcpy(d.first, first, (cells + 1) * sizeof(int), cudaMemcpyHostToDevice)) ||
        !ok(cudaMemcpy(d.points, points, (size_t)n * sizeof(Surfel), cudaMemcpyHostToDevice)))
        return -1;
    direct<<<(n + 127) / 128, 128>>>(*t, *v, d.points, d.first, d.base, n, d.counts, nullptr);
    size_t bytes = 0;
    if (!ok(cudaGetLastError()) || !ok(cudaMemset(d.counts + n, 0, sizeof(int64_t))) ||
        !ok(cub::DeviceScan::ExclusiveSum(nullptr, bytes, d.counts, d.counts, n + 1)) ||
        !ok(cudaMalloc(&d.scratch, bytes)) ||
        !ok(cub::DeviceScan::ExclusiveSum(d.scratch, bytes, d.counts, d.counts, n + 1)))
        return -1;
    int64_t count;
    if (!ok(cudaMemcpy(&count, d.counts + n, sizeof(count), cudaMemcpyDeviceToHost)) || count < 0 ||
        count > INT32_MAX)
        return -1;
    *added = count;
    if (!count)
        return 0;
    if (!ok(cudaMalloc(&d.edges, (size_t)count * sizeof(SEdge))))
        return -1;
    direct<<<(n + 127) / 128, 128>>>(*t, *v, d.points, d.first, d.base, n, d.counts, d.edges);
    *out = (SEdge *)malloc((size_t)count * sizeof(SEdge));
    return *out && ok(cudaGetLastError()) &&
            ok(cudaMemcpy(*out, d.edges, (size_t)count * sizeof(SEdge), cudaMemcpyDeviceToHost))
        ? 0
        : -1;
}
