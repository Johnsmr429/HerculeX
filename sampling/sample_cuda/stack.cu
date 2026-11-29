#include "../stack_backend.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <limits.h>
#include <mutex>
#include <new>
#include <stdio.h>
#include <vector>

namespace {
using Texture = cudaTextureObject_t;
constexpr int tile = 256;
struct Grid {
    int brick[3], count[3];
    Texture *textures;
    int *seen, *keys, *size;
};
struct Patch {
    int h, w, stride, layers;
    const float *planes;
};
struct Ray {
    float3 p, n;
};

__device__ float interp(const float *v, int w, float fy, float fx) {
    float a = v[0] * (1 - fx) + v[1] * fx, b = v[w] * (1 - fx) + v[w + 1] * fx;
    return a * (1 - fy) + b * fy;
}

__device__ Ray column(Patch p, int y, int x) {
    double gy = fmin((double)y / p.stride, p.h - 1.000001),
           gx = fmin((double)x / p.stride, p.w - 1.000001);
    int r = (int)gy, c = (int)gx;
    float fy = gy - r, fx = gx - c;
    size_t plane = (size_t)p.h * p.w;
    const float *v = p.planes + (size_t)r * p.w + c;
    Ray out = {};
    if (interp(v, p.w, fy, fx) <= .999f) {
        out.p.x = NAN;
        return out;
    }
    out.p = make_float3(interp(v + plane, p.w, fy, fx), interp(v + 2 * plane, p.w, fy, fx),
        interp(v + 3 * plane, p.w, fy, fx));
    float nx = interp(v + 4 * plane, p.w, fy, fx), ny = interp(v + 5 * plane, p.w, fy, fx),
          nz = interp(v + 6 * plane, p.w, fy, fx);
    float d = fmaxf(sqrtf(nx * nx + ny * ny + nz * nz), 1e-9f);
    out.n = make_float3(nx / d, ny / d, nz / d);
    return out;
}

__device__ int3 sample_floor(Ray r, int depth) {
    return make_int3(__float2int_rd(fmaf(depth, r.n.x, r.p.x)),
        __float2int_rd(fmaf(depth, r.n.y, r.p.y)), __float2int_rd(fmaf(depth, r.n.z, r.p.z)));
}

__global__ void plan(Grid g, Patch p, int y0, int x0, int w, int pixels, int stamp, Ray *rays) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels)
        return;
    Ray r = column(p, y0 + i / w, x0 + i % w);
    rays[i] = r;
    if (isnan(r.p.x))
        return;
    int first = -(p.layers / 2);
    int3 a = sample_floor(r, first), b = sample_floor(r, first + p.layers - 1);
    if (max(a.z, b.z) + 1 < 0 || max(a.y, b.y) + 1 < 0 || max(a.x, b.x) + 1 < 0)
        return;
    for (int z = max(0, min(a.z, b.z)) / g.brick[0];
        z < g.count[0] && z <= (max(a.z, b.z) + 1) / g.brick[0]; z++)
        for (int y = max(0, min(a.y, b.y)) / g.brick[1];
            y < g.count[1] && y <= (max(a.y, b.y) + 1) / g.brick[1]; y++)
            for (int x = max(0, min(a.x, b.x)) / g.brick[2];
                x < g.count[2] && x <= (max(a.x, b.x) + 1) / g.brick[2]; x++) {
                int id = (z * g.count[1] + y) * g.count[2] + x;
                if (atomicAdd(g.seen + id, 0) != stamp && atomicExch(g.seen + id, stamp) != stamp)
                    g.keys[atomicAdd(g.size, 1)] = id;
            }
}

__device__ float voxel(Grid g, int z, int y, int x) {
    if (x < 0 || y < 0 || z < 0)
        return 0;
    int iz = z / g.brick[0], iy = y / g.brick[1], ix = x / g.brick[2];
    if (iz >= g.count[0] || iy >= g.count[1] || ix >= g.count[2])
        return 0;
    Texture t = g.textures[(iz * g.count[1] + iy) * g.count[2] + ix];
    return t ? 255 *
            tex3D<float>(t, (x % g.brick[2]) + .5f, (y % g.brick[1]) + .5f, (z % g.brick[0]) + .5f)
             : 0;
}

__device__ float sample(Grid g, float z, float y, float x) {
    int iz = __float2int_rd(z), iy = __float2int_rd(y), ix = __float2int_rd(x);
    float fz = z - iz, fy = y - iy, fx = x - ix;
    if (iz >= 0 && iy >= 0 && ix >= 0) {
        int bz = iz / g.brick[0], by = iy / g.brick[1], bx = ix / g.brick[2];
        if (bz >= g.count[0] || by >= g.count[1] || bx >= g.count[2])
            return 0;
        int rz = iz % g.brick[0], ry = iy % g.brick[1], rx = ix % g.brick[2];
        if (rz + 1 < g.brick[0] && ry + 1 < g.brick[1] && rx + 1 < g.brick[2]) {
            Texture t = g.textures[(bz * g.count[1] + by) * g.count[2] + bx];
            return t ? 255 * tex3D<float>(t, rx + .5f + fx, ry + .5f + fy, rz + .5f + fz) : 0;
        }
    }
    float v = 0;
    for (int k = 0; k < 8; k++) {
        int a = k >> 2, b = (k >> 1) & 1, c = k & 1;
        float weight = (a ? fz : 1 - fz) * (b ? fy : 1 - fy) * (c ? fx : 1 - fx);
        v = fmaf(weight, voxel(g, iz + a, iy + b, ix + c), v);
    }
    return v;
}

__global__ void flatten(Grid g, const Ray *rays, int pixels, int layers, uint8_t *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels)
        return;
    Ray r = rays[i];
    for (int l = 0; l < layers; l++) {
        float d = l - layers / 2;
        out[(size_t)l * pixels + i] = isnan(r.p.x)
            ? 0
            : __float2uint_rn(
                  sample(g, fmaf(d, r.n.z, r.p.z), fmaf(d, r.n.y, r.p.y), fmaf(d, r.n.x, r.p.x)));
    }
}

struct Slot {
    cudaArray_t array{};
    Texture texture{};
    int key = -1, age = 0;
};
struct Cache {
    HxStackStore store;
    Grid g{};
    std::mutex lock;
    int stamp = 0;
    size_t bytes = 0, grid_bytes = 0, out_bytes = 0;
    cudaStream_t stream{};
    std::vector<Slot> slots;
    std::vector<int> index, keys;
    Ray *rays = nullptr;
    float *planes = nullptr;
    uint8_t *out = nullptr;
};

bool ok(cudaError_t e) {
    if (e == cudaSuccess)
        return true;
    fprintf(stderr, "stack sampling: %s\n", cudaGetErrorString(e));
    return false;
}
void close_store(void *opaque) {
    Cache *c = (Cache *)opaque;
    if (!c)
        return;
    if (c->stream)
        ok(cudaStreamSynchronize(c->stream));
    for (auto &slot : c->slots) {
        if (slot.texture)
            ok(cudaDestroyTextureObject(slot.texture));
        if (slot.array)
            ok(cudaFreeArray(slot.array));
    }
    cudaFree(c->g.textures);
    cudaFree(c->g.seen);
    cudaFree(c->g.keys);
    cudaFree(c->g.size);
    cudaFree(c->rays);
    cudaFree(c->planes);
    cudaFree(c->out);
    if (c->stream)
        ok(cudaStreamDestroy(c->stream));
    delete c;
}
void *open_store(const HxStackStore *s, size_t budget) {
    Cache *c = new (std::nothrow) Cache();
    if (!c)
        return nullptr;
    c->store = *s;
    size_t keys = 1, bytes = 1;
    for (int a = 0; a < 3; a++) {
        if (s->grid[a] <= 0 || s->brick[a] <= 0 || (size_t)s->grid[a] > INT_MAX / keys ||
            (size_t)s->brick[a] > INT_MAX / bytes) {
            close_store(c);
            return nullptr;
        }
        c->g.count[a] = s->grid[a];
        c->g.brick[a] = s->brick[a];
        keys *= s->grid[a];
        bytes *= s->brick[a];
    }
    c->bytes = bytes;
    size_t slots = std::min((size_t)2048, std::min(keys, budget / bytes));
    if (!slots) {
        close_store(c);
        return nullptr;
    }
    try {
        c->slots.resize(slots);
        c->keys.resize(keys);
        c->index.assign(keys, -1);
    } catch (const std::bad_alloc &) {
        close_store(c);
        return nullptr;
    }
    if (!ok(cudaStreamCreateWithFlags(&c->stream, cudaStreamNonBlocking)) ||
        !ok(cudaMalloc(&c->g.textures, keys * sizeof(Texture))) ||
        !ok(cudaMalloc(&c->g.seen, keys * sizeof(int))) ||
        !ok(cudaMalloc(&c->g.keys, keys * sizeof(int))) ||
        !ok(cudaMalloc(&c->g.size, sizeof(int))) ||
        !ok(cudaMemsetAsync(c->g.textures, 0, keys * sizeof(Texture), c->stream)) ||
        !ok(cudaMemsetAsync(c->g.seen, 0, keys * sizeof(int), c->stream)) ||
        !ok(cudaMalloc(&c->rays, tile * tile * sizeof(Ray))) ||
        !ok(cudaStreamSynchronize(c->stream))) {
        close_store(c);
        return nullptr;
    }
    return c;
}

bool bind_brick(Cache &c, int id, Slot &slot) {
    int64_t offset = c.store.offsets[id];
    if (offset < 0 || c.bytes > (size_t)c.store.mapped ||
        (size_t)offset > (size_t)c.store.mapped - c.bytes)
        return false;
    if (slot.key >= 0) {
        if (!ok(cudaMemsetAsync(c.g.textures + slot.key, 0, sizeof(Texture), c.stream)))
            return false;
        c.index[slot.key] = -1;
        slot.key = -1;
    }
    int *b = c.g.brick;
    cudaExtent extent = make_cudaExtent(b[2], b[1], b[0]);
    if (!slot.array) {
        cudaChannelFormatDesc channel = cudaCreateChannelDesc<uint8_t>();
        if (!ok(cudaMalloc3DArray(&slot.array, &channel, extent)))
            return false;
        cudaResourceDesc resource = {};
        resource.resType = cudaResourceTypeArray;
        resource.res.array.array = slot.array;
        cudaTextureDesc desc = {};
        desc.readMode = cudaReadModeNormalizedFloat;
        desc.filterMode = cudaFilterModeLinear;
        for (int a = 0; a < 3; a++)
            desc.addressMode[a] = cudaAddressModeClamp;
        if (!ok(cudaCreateTextureObject(&slot.texture, &resource, &desc, nullptr)))
            return false;
    }
    cudaMemcpy3DParms cp = {};
    cp.extent = extent;
    cp.kind = cudaMemcpyHostToDevice;
    cp.dstArray = slot.array;
    cp.srcPtr = make_cudaPitchedPtr((void *)(c.store.bytes + offset), b[2], b[2], b[1]);
    slot.key = id;
    slot.age = c.stamp;
    c.index[id] = (int)(&slot - c.slots.data());
    return ok(cudaMemcpy3DAsync(&cp, c.stream)) &&
        ok(cudaMemcpyAsync(
            c.g.textures + id, &slot.texture, sizeof(Texture), cudaMemcpyHostToDevice, c.stream));
}

bool sample_tile(Cache &c, const HxStackGrid &mesh, Patch p, int y, int x, int h, int w) {
    int pixels = h * w;
    if (c.stamp == INT_MAX) {
        if (!ok(cudaMemsetAsync(c.g.seen, 0, c.keys.size() * sizeof(int), c.stream)))
            return false;
        for (Slot &s : c.slots)
            s.age = 0;
        c.stamp = 0;
    }
    c.stamp++;
    if (!ok(cudaMemsetAsync(c.g.size, 0, sizeof(int), c.stream)))
        return false;
    plan<<<(pixels + 127) / 128, 128, 0, c.stream>>>(c.g, p, y, x, w, pixels, c.stamp, c.rays);
    int needed;
    if (!ok(cudaGetLastError()) ||
        !ok(cudaMemcpyAsync(&needed, c.g.size, sizeof(int), cudaMemcpyDeviceToHost, c.stream)) ||
        !ok(cudaStreamSynchronize(c.stream)) || needed < 0 || (size_t)needed > c.keys.size() ||
        !ok(cudaMemcpyAsync(c.keys.data(), c.g.keys, (size_t)needed * sizeof(int),
            cudaMemcpyDeviceToHost, c.stream)) ||
        !ok(cudaStreamSynchronize(c.stream)))
        return false;
    size_t live = 0;
    for (int j = 0; j < needed; j++) {
        int id = c.keys[j], slot = c.index[id];
        if (c.store.offsets[id] < 0)
            continue;
        live++;
        if (slot >= 0)
            c.slots[slot].age = c.stamp;
    }
    if (live > c.slots.size()) {
        if (h >= w && h > 1)
            return sample_tile(c, mesh, p, y, x, h / 2, w) &&
                sample_tile(c, mesh, p, y + h / 2, x, h - h / 2, w);
        if (w > 1)
            return sample_tile(c, mesh, p, y, x, h, w / 2) &&
                sample_tile(c, mesh, p, y, x + w / 2, h, w - w / 2);
        return false;
    }
    for (int j = 0; j < needed; j++) {
        int id = c.keys[j];
        if (c.store.offsets[id] < 0 || c.index[id] >= 0)
            continue;
        Slot &slot = *std::min_element(c.slots.begin(), c.slots.end(),
            [](const Slot &a, const Slot &b) { return a.age < b.age; });
        if (!bind_brick(c, id, slot))
            return false;
    }
    flatten<<<(pixels + 127) / 128, 128, 0, c.stream>>>(c.g, c.rays, pixels, p.layers, c.out);
    size_t width = (size_t)(p.w - 1) * p.stride + 1, height = (size_t)(p.h - 1) * p.stride + 1;
    cudaMemcpy3DParms cp = {};
    cp.srcPtr = make_cudaPitchedPtr(c.out, w, w, h);
    cp.dstPtr = make_cudaPitchedPtr(mesh.output, width, width, height);
    cp.dstPos = make_cudaPos(x, y, 0);
    cp.extent = make_cudaExtent(w, h, p.layers);
    cp.kind = cudaMemcpyDeviceToHost;
    return ok(cudaGetLastError()) && ok(cudaMemcpy3DAsync(&cp, c.stream));
}

template <class T> bool reserve(T **ptr, size_t &cap, size_t bytes) {
    if (bytes <= cap)
        return true;
    if (!ok(cudaFree(*ptr)))
        return false;
    *ptr = nullptr;
    cap = 0;
    if (!ok(cudaMalloc(ptr, bytes)))
        return false;
    cap = bytes;
    return true;
}

int sample_grid(void *opaque, const HxStackGrid *mesh) {
    Cache &c = *(Cache *)opaque;
    std::lock_guard<std::mutex> guard(c.lock);
    if (mesh->rows < 2 || mesh->cols < 2 || mesh->stride <= 0 || mesh->layers <= 0)
        return -1;
    size_t bytes = (size_t)mesh->rows * mesh->cols * 7 * sizeof(float);
    if (!reserve(&c.planes, c.grid_bytes, bytes) ||
        !reserve(&c.out, c.out_bytes, (size_t)tile * tile * mesh->layers) ||
        !ok(cudaMemcpyAsync(c.planes, mesh->planes, bytes, cudaMemcpyHostToDevice, c.stream)))
        return -1;
    Patch p = {mesh->rows, mesh->cols, mesh->stride, mesh->layers, c.planes};
    int64_t height = (int64_t)(p.h - 1) * p.stride + 1, width = (int64_t)(p.w - 1) * p.stride + 1;
    if (height > INT_MAX - tile || width > INT_MAX - tile)
        return -1;
    for (int y = 0; y < height; y += tile)
        for (int x = 0; x < width; x += tile)
            if (!sample_tile(c, *mesh, p, y, x, std::min(tile, (int)height - y),
                    std::min(tile, (int)width - x)))
                return -1;
    return ok(cudaStreamSynchronize(c.stream)) ? 0 : -1;
}
}
extern "C" const HxStackBackend *hx_texture_backend(void) {
    static const HxStackBackend api = {open_store, sample_grid, close_store};
    return &api;
}
