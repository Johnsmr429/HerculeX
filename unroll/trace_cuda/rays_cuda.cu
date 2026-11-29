#include <cuda_runtime.h>
#include <cub/device/device_select.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#define HX_RAY_FN static __device__ inline
#include "ray_math.h"

namespace {
bool ok(cudaError_t e) {
    if (e == cudaSuccess)
        return true;
    fprintf(stderr, "trace rays: %s\n", cudaGetErrorString(e));
    return false;
}
template <class T> struct Buffer {
    T *p = nullptr;
    ~Buffer() {
        if (p)
            ok(cudaFree(p));
    }
    bool alloc(size_t n) { return ok(cudaMalloc(&p, (n ? n : 1) * sizeof(T))); }
    bool load(const T *src, size_t n) {
        return alloc(n) && (!n || ok(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice)));
    }
};
struct Context {
    HxRayGrid g, host;
    Buffer<Surfel> surf;
    Buffer<SEdge> edge;
    Buffer<int64_t> off;
    Buffer<int> eid, to, cell;
};
void close_rays(void *ctx) { delete static_cast<Context *>(ctx); }
void *open_rays(const HxRayGrid *h) {
    Context *c = new (std::nothrow) Context;
    if (!c)
        return nullptr;
    c->host = c->g = *h;
    if (h->ni8 || h->bu8 || h->pi8 || h->nsurf <= 0 || h->nsurf > INT32_MAX ||
        !c->surf.load(h->surfels, h->nsurf) || !c->edge.load(h->edges, h->nedges) ||
        !c->off.load(h->adj_off, h->nsurf + 1) || !c->eid.load(h->adj_eid, 2 * h->nedges) ||
        !c->to.load(h->adj_to, 2 * h->nedges) ||
        !c->cell.load(h->cell_first, (size_t)h->GX * h->GY * h->GZ + 1)) {
        delete c;
        return nullptr;
    }
    c->g.surfels = c->surf.p;
    c->g.edges = c->edge.p;
    c->g.adj_off = c->off.p;
    c->g.adj_eid = c->eid.p;
    c->g.adj_to = c->to.p;
    c->g.cell_first = c->cell.p;
    return c;
}

__global__ void identity(int *parent, int *id, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        parent[i] = i;
        id[i] = i;
    }
}
__device__ int root(int *p, int i) {
    int a = atomicAdd(p + i, 0);
    while (a != i) {
        i = a;
        a = atomicAdd(p + i, 0);
    }
    return i;
}
__global__ void link_components(int *p, const SEdge *edge, int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
        i += (int64_t)gridDim.x * blockDim.x) {
        int a = edge[i].a, b = edge[i].b;
        while (true) {
            a = root(p, a);
            b = root(p, b);
            if (a == b)
                break;
            int hi = max(a, b), lo = min(a, b);
            if (atomicCAS(p + hi, hi, lo) == hi)
                break;
        }
    }
}
__global__ void keys(int *parent, int *keys, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        keys[i] = root(parent, i);
}
__global__ void stamp_keys(HxRayGrid g, const int *comp, int *cell_key) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.nsurf)
        return;
    int j = g.cell_first[g.surfels[i].cell];
    while (comp[j] != comp[i])
        j++;
    cell_key[i] = j;
}
__global__ void components(HxRayGrid g, Surfel *surf, SEdge *edges, float radius, const int *keys,
    const int *ids, int *queue, int *stamp, const int *cell_key) {
    int lo = blockIdx.x * blockDim.x + threadIdx.x;
    if (lo >= g.nsurf || (lo && keys[lo - 1] == keys[lo]))
        return;
    int hi = lo + 1;
    while (hi < g.nsurf && keys[hi] == keys[lo])
        hi++;
    for (int j = lo; j < hi; j++)
        hx_y_at(&g, edges, ids[j]);
    for (int j = lo; j < hi; j++) {
        int seed = ids[j];
        if (surf[seed].patch < 0)
            hx_grow_at(&g, surf, seed, seed, radius, queue + lo, stamp, cell_key);
    }
}
__global__ void seed_flags(const Surfel *s, int *flags, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        flags[i] = s[i].patch == i;
}
__global__ void dense_labels(Surfel *s, const int *prefix, int *labels, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        s[i].patch = labels[i] = prefix[s[i].patch];
}
__global__ void cut_flags(const SEdge *edges, uint8_t *flags, int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
        i += (int64_t)gridDim.x * blockDim.x)
        flags[i] = edges[i].cut;
}
int large_component(const HxRayGrid &g) {
    constexpr int limit = 32768;
    if (g.nsurf < limit)
        return 0;
    uint8_t *seen = (uint8_t *)calloc((size_t)g.nsurf, 1);
    int *queue = (int *)malloc(limit * sizeof(int));
    int large = 0;
    if (!seen || !queue)
        large = -1;
    for (int seed = 0; !large && seed < g.nsurf; seed++) {
        if (seen[seed])
            continue;
        queue[0] = seed;
        seen[seed] = 1;
        int end = 1;
        for (int at = 0; at < end && !large; at++)
            for (int64_t e = g.adj_off[queue[at]]; e < g.adj_off[queue[at] + 1]; e++) {
                int v = g.adj_to[e];
                if (seen[v])
                    continue;
                seen[v] = 1;
                queue[end++] = v;
                if (end == limit) {
                    large = 1;
                    break;
                }
            }
    }
    free(seen);
    free(queue);
    return large;
}

int patch(void *ctx, float radius, Surfel *host, SEdge *edge, int *patches, int64_t *cuts) {
    Context &c = *(Context *)ctx;
    int n = (int)c.g.nsurf, blocks = 1 + (n - 1) / 128;
    int large = large_component(c.host);
    if (large < 0)
        return -1;
    if (large) {
        puts("trace: ordered patch growth on CPU for a large component; rays on CUDA");
        if (hx_ray_host_patches(&c.host, radius, host, edge, patches, cuts))
            return -1;
        return ok(cudaMemcpy(c.surf.p, host, (size_t)n * sizeof(*host), cudaMemcpyHostToDevice)) &&
                ok(cudaMemcpy(c.edge.p, edge, c.g.nedges * sizeof(*edge), cudaMemcpyHostToDevice))
            ? 0
            : -1;
    }
    Buffer<int> parent, comp, ids, ordered, sorted, cell, stamp, queue;
    if (!parent.alloc(n) || !comp.alloc(n) || !ids.alloc(n) || !ordered.alloc(n) ||
        !sorted.alloc(n) || !cell.alloc(n) || !stamp.alloc(n) || !queue.alloc(n))
        return -1;
    identity<<<blocks, 128>>>(parent.p, ids.p, n);
    link_components<<<512, 128>>>(parent.p, c.edge.p, c.g.nedges);
    keys<<<blocks, 128>>>(parent.p, comp.p, n);
    stamp_keys<<<blocks, 128>>>(c.g, comp.p, cell.p);
    size_t sort_bytes = 0, scan_bytes = 0;
    if (!ok(cudaGetLastError()) ||
        !ok(cub::DeviceRadixSort::SortPairs(
            nullptr, sort_bytes, comp.p, sorted.p, ids.p, ordered.p, n)) ||
        !ok(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, parent.p, comp.p, n)))
        return -1;
    Buffer<char> scratch;
    if (!scratch.alloc(sort_bytes > scan_bytes ? sort_bytes : scan_bytes) ||
        !ok(cub::DeviceRadixSort::SortPairs(
            scratch.p, sort_bytes, comp.p, sorted.p, ids.p, ordered.p, n)) ||
        !ok(cudaMemset(stamp.p, -1, n * sizeof(int))))
        return -1;
    components<<<blocks, 128>>>(
        c.g, c.surf.p, c.edge.p, radius, sorted.p, ordered.p, queue.p, stamp.p, cell.p);
    seed_flags<<<blocks, 128>>>(c.surf.p, parent.p, n);
    if (!ok(cudaGetLastError()) ||
        !ok(cub::DeviceScan::ExclusiveSum(scratch.p, scan_bytes, parent.p, comp.p, n)))
        return -1;
    dense_labels<<<blocks, 128>>>(c.surf.p, comp.p, ids.p, n);
    int *labels = (int *)malloc((size_t)n * sizeof(int));
    if (!labels)
        return -1;
    bool success = ok(cudaGetLastError()) &&
        ok(cudaMemcpy(labels, ids.p, (size_t)n * sizeof(int), cudaMemcpyDeviceToHost));
    *patches = 0;
    if (success)
        for (int i = 0; i < n; i++) {
            host[i].patch = labels[i];
            if (labels[i] >= *patches)
                *patches = labels[i] + 1;
        }
    free(labels);
    *cuts = 0;
    if (!success || !c.g.nedges)
        return success ? 0 : -1;
    Buffer<uint8_t> flags;
    if (!flags.alloc(c.g.nedges))
        return -1;
    cut_flags<<<512, 128>>>(c.edge.p, flags.p, c.g.nedges);
    uint8_t *out = (uint8_t *)malloc(c.g.nedges);
    if (!out)
        return -1;
    success =
        ok(cudaGetLastError()) && ok(cudaMemcpy(out, flags.p, c.g.nedges, cudaMemcpyDeviceToHost));
    if (success)
        for (int64_t i = 0; i < c.g.nedges; i++) {
            edge[i].cut = out[i];
            *cuts += out[i];
        }
    free(out);
    return success ? 0 : -1;
}

struct Valid {
    __device__ bool operator()(const SEdge &v) const { return v.a >= 0; }
    __device__ bool operator()(const RayObs &v) const { return v.lower >= 0; }
    __device__ bool operator()(const PairI32 &v) const { return v.a >= 0; }
    __device__ bool operator()(const StitchLink &v) const { return v.ca >= 0; }
};

template <class T> struct Selection {
    Buffer<T> slots, selected;
    Buffer<int> count;
    Buffer<char> scratch;
    size_t bytes = 0;
    T **out;
    int64_t *size, capacity = 0;
    Selection(T **out, int64_t *size) : out(out), size(size) {}
    bool open(int n) {
        return slots.alloc(n) && selected.alloc(n) && count.alloc(1) &&
            ok(cub::DeviceSelect::If(nullptr, bytes, slots.p, selected.p, count.p, n, Valid{})) &&
            scratch.alloc(bytes);
    }
    bool clear(int n) { return ok(cudaMemset(slots.p, 0xff, (size_t)n * sizeof(T))); }
    bool collect(int n) {
        int kept = 0;
        if (!ok(cub::DeviceSelect::If(
                scratch.p, bytes, slots.p, selected.p, count.p, n, Valid{})) ||
            !ok(cudaMemcpy(&kept, count.p, sizeof(int), cudaMemcpyDeviceToHost)) || kept < 0 ||
            kept > n)
            return false;
        if (!kept)
            return true;
        if (*size + kept > capacity) {
            capacity = *size + kept + *size / 2;
            T *grown = (T *)realloc(*out, capacity * sizeof(T));
            if (!grown)
                return false;
            *out = grown;
        }
        if (!ok(cudaMemcpy(
                *out + *size, selected.p, (size_t)kept * sizeof(T), cudaMemcpyDeviceToHost)))
            return false;
        *size += kept;
        return true;
    }
};

__global__ void geometry_kernel(
    HxRayGrid g, int begin, int n, double reach, SEdge *bridge, RayObs *ray, PairI32 *pair) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    hx_gap_at(&g, begin + i, reach, bridge + 4 * i);
    int count;
    hx_normal_at(&g, begin + i, ray + i, pair + 84 * i, &count);
}

int geometry(void *ctx, double reach, SEdge **b, int64_t *nb, RayObs **r, int64_t *nr, PairI32 **p,
    int64_t *np) {
    Context &c = *(Context *)ctx;
    int tile = (int)(c.g.nsurf < 16384 ? c.g.nsurf : 16384);
    Selection<SEdge> edges(b, nb);
    Selection<RayObs> rays(r, nr);
    Selection<PairI32> pairs(p, np);
    if (!edges.open(tile * 4) || !rays.open(tile) || !pairs.open(tile * 84))
        return -1;
    for (int64_t u = 0; u < c.g.nsurf; u += tile) {
        int n = (int)(c.g.nsurf - u < tile ? c.g.nsurf - u : tile);
        if (!edges.clear(4 * n) || !rays.clear(n) || !pairs.clear(84 * n))
            return -1;
        geometry_kernel<<<(n + 127) / 128, 128>>>(
            c.g, (int)u, n, reach, edges.slots.p, rays.slots.p, pairs.slots.p);
        if (!ok(cudaGetLastError()) || !edges.collect(n * 4) || !rays.collect(n) ||
            !pairs.collect(n * 84))
            return -1;
    }
    return 0;
}

__global__ void set_winding(Surfel *s, const int *w, int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
        i += (int64_t)gridDim.x * blockDim.x)
        s[i].winding = w[i];
}
__global__ void stitch_kernel(HxRayGrid g, HxStitchSweep sweep, int begin, int n, StitchLink *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        hx_stitch_at(&g, &sweep, begin + i, out + 12 * i);
}
int stitch(void *ctx, const HxStitchSweep *h, const int *wind, StitchLink **links, int64_t *count) {
    Context &c = *(Context *)ctx;
    Buffer<int> roots, wc, sizes, w;
    if (!roots.load(h->patch_root, h->patches) || !wc.load(h->patch_wc, h->patches) ||
        !sizes.load(h->root_sz, h->patches) || !w.load(wind, c.g.nsurf))
        return -1;
    HxStitchSweep sweep = *h;
    sweep.patch_root = roots.p;
    sweep.patch_wc = wc.p;
    sweep.root_sz = sizes.p;
    set_winding<<<512, 128>>>(c.surf.p, w.p, c.g.nsurf);
    int tile = (int)(c.g.nsurf < 16384 ? c.g.nsurf : 16384);
    Selection<StitchLink> selected(links, count);
    if (!ok(cudaGetLastError()) || !selected.open(tile * 12))
        return -1;
    for (int64_t u = 0; u < c.g.nsurf; u += tile) {
        int n = (int)(c.g.nsurf - u < tile ? c.g.nsurf - u : tile);
        if (!selected.clear(n * 12))
            return -1;
        stitch_kernel<<<(n + 127) / 128, 128>>>(c.g, sweep, (int)u, n, selected.slots.p);
        if (!ok(cudaGetLastError()) || !selected.collect(n * 12))
            return -1;
    }
    return 0;
}
}
extern "C" const HxRayBackend *hx_ray_backend(void) {
    static const HxRayBackend api = {open_rays, patch, geometry, stitch, close_rays};
    return &api;
}
