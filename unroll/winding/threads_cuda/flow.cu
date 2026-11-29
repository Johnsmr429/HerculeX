#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <utility>
#include <stdio.h>
#include <limits.h>
#include <pthread.h>
#include "../level_device.h"

typedef unsigned long long Count;
typedef struct {
    int n, size, active, candidates, frontier, distance, turn;
    Count flow, offered, moved, energy;
    int source, sink, jump, invalid;
} Counters;

__device__ void queued(int id, int *marks, int stamp, int *vertices, int *size) {
    if (atomicAdd(marks + id, 0) != stamp && atomicExch(marks + id, stamp) != stamp)
        vertices[atomicAdd(size, 1)] = id;
}

__global__ void roots(const long long *terminal, int *label, int *front, Counters *c, bool source) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < c->n; i += blockDim.x * gridDim.x) {
        int h = (source ? terminal[i] > 0 : terminal[i] < 0) ? 0 : c->n;
        label[i] = h;
        if (!h)
            front[atomicAdd(&c->size, 1)] = i;
    }
}

__global__ void begin_level(Counters *c) {
    c->frontier = c->size;
    c->size = 0;
    c->distance++;
}

__global__ void visit(const int *front, int *out, const int *first, const int2 *arcs,
    const int *cap, int *label, Counters *c, bool source) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < c->frontier;
        i += blockDim.x * gridDim.x) {
        int v = front[i];
        for (int e = first[v]; e < first[v + 1]; e++) {
            int2 a = arcs[e];
            if (cap[source ? e : a.y] > 0 && atomicAdd(label + a.x, 0) == c->n &&
                atomicCAS(label + a.x, c->n, c->distance) == c->n)
                out[atomicAdd(&c->size, 1)] = a.x;
        }
    }
}

__global__ void start_active(
    const long long *terminal, const int *label, int *active, Counters *c) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < c->n; i += blockDim.x * gridDim.x)
        if (terminal[i] > 0 && label[i] < c->n)
            active[atomicAdd(&c->active, 1)] = i;
}

__global__ void begin_pass(Counters *c) {
    c->candidates = 0;
    c->turn++;
}

__device__ void push_vertex(int i, const int *active, int *candidate, int *marks, const int *first,
    const int2 *arcs, int *cap, long long *terminal, const int *label, int *current, Counters *c) {
    {
        int v = active[i], h = label[v];
        long long amount = (long long)atomicAdd((Count *)(terminal + v), 0ULL);
        if (amount <= 0 || h == c->n)
            return;
        long long before = amount;
        int stamp = c->turn;
        int e = current[v];
        for (; amount > 0 && e < first[v + 1]; e++) {
            int2 a = arcs[e];
            if (h != label[a.x] + 1)
                continue;
            int allowed = cap[e];
            if (allowed <= 0)
                continue;
            int sent = amount < allowed ? (int)amount : allowed;
            cap[e] -= sent;
            cap[a.y] += sent;
            long long old = (long long)atomicAdd((Count *)(terminal + a.x), (Count)sent);
            if (old < 0) {
                long long take = -old < sent ? -old : sent;
                atomicAdd(&c->flow, (Count)take);
            }
            if (old + sent > 0)
                queued(a.x, marks, stamp, candidate, &c->candidates);
            amount -= sent;
            if (!amount && sent < allowed)
                break;
        }
        current[v] = e;
        long long now = (long long)atomicAdd((Count *)(terminal + v), (Count)(amount - before)) +
            amount - before;
        if (now > 0)
            queued(v, marks, stamp, candidate, &c->candidates);
    }
}

__device__ void new_height(int i, const int *candidate, int *pending, const int *first,
    const int2 *arcs, const int *cap, const long long *terminal, const int *old, Counters *c) {
    {
        int v = candidate[i], low = c->n;
        if (terminal[v] <= 0) {
            pending[i] = -1;
            return;
        }
        for (int e = first[v]; e < first[v + 1]; e++)
            if (cap[e] > 0)
                low = min(low, old[arcs[e].x] + 1);
        pending[i] = low;
    }
}

__device__ void activate_vertex(int i, const int *candidate, const int *pending, int *active,
    int *label, const int *first, int *current, Counters *c) {
    {
        int h = pending[i];
        if (h < 0)
            return;
        int v = candidate[i];
        if (label[v] != h)
            current[v] = first[v];
        label[v] = h;
        if (h < c->n)
            active[atomicAdd(&c->active, 1)] = v;
    }
}

typedef struct {
    int n, m, blocks;
    int *first, *cap, *label, *one, *two, *marks, *pending, *current, *side, *x;
    int *p, *q, *k, *forward, *up, *down;
    int2 *arcs;
    long long *terminal;
    Counters *c;
    void *arena;
    cudaStream_t stream;
} Flow;

static bool checked(cudaError_t status) {
    if (status == cudaSuccess)
        return true;
    fprintf(stderr, "winding backend: %s\n", cudaGetErrorString(status));
    return false;
}

static void close_flow(void *opaque) {
    Flow *f = (Flow *)opaque;
    if (!f)
        return;
    if (f->stream)
        checked(cudaStreamSynchronize(f->stream));
    if (f->arena)
        checked(cudaFree(f->arena));
    if (f->stream)
        checked(cudaStreamDestroy(f->stream));
    free(f);
}

static bool upload(Flow *f, void *dst, const void *src, size_t bytes) {
    return checked(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, f->stream));
}

static bool download(Flow *f, void *dst, const void *src, size_t bytes) {
    return checked(cudaGetLastError()) &&
        checked(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, f->stream)) &&
        checked(cudaStreamSynchronize(f->stream));
}

__global__ void expand_bias(Flow f) {
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < f.m; t += gridDim.x * blockDim.x)
        f.forward[t] = t + f.current[f.p[t]];
}

static void *open_flow(const HxLevelTopology *s) {
    Flow *f = (Flow *)calloc(1, sizeof(*f));
    if (!f)
        return NULL;
    size_t n = s->vertices, m = s->terms;
    f->n = n;
    f->m = m;
    size_t bytes = 256 + (2 * sizeof(int2) + 8 * sizeof(int)) * m +
        (sizeof(long long) + 9 * sizeof(int)) * n + sizeof(int);
    int device;
    cudaDeviceProp prop;
    if (!checked(cudaGetDevice(&device)) || !checked(cudaGetDeviceProperties(&prop, device)) ||
        !checked(cudaStreamCreateWithFlags(&f->stream, cudaStreamNonBlocking)) ||
        !checked(cudaMalloc(&f->arena, bytes))) {
        close_flow(f);
        return NULL;
    }
    f->blocks = prop.multiProcessorCount * 4;
    f->c = (Counters *)f->arena;
    f->arcs = (int2 *)((char *)f->arena + 256);
    f->terminal = (long long *)(f->arcs + 2 * m);
    f->cap = (int *)(f->terminal + n);
    f->first = f->cap + 2 * m;
    f->label = f->first + n + 1;
    f->one = f->label + n;
    f->two = f->one + n;
    f->marks = f->two + n;
    f->pending = f->marks + n;
    f->current = f->pending + n;
    f->side = f->current + n;
    f->x = f->side + n;
    f->p = f->x + n;
    f->q = f->p + m;
    f->k = f->q + m;
    f->forward = f->k + m;
    f->up = f->forward + m;
    f->down = f->up + m;
    static_assert(sizeof(HxLevelArc) == sizeof(int2), "arc layout");
    bool ok = upload(f, f->first, s->first, (n + 1) * sizeof(int)) &&
        upload(f, f->arcs, s->arcs, 2 * m * sizeof(int2)) &&
        upload(f, f->p, s->p, m * sizeof(int)) && upload(f, f->q, s->q, m * sizeof(int)) &&
        upload(f, f->k, s->k, m * sizeof(int));
    if (s->bias) {
        ok = ok && upload(f, f->current, s->bias, n * sizeof(int));
        if (ok)
            expand_bias<<<f->blocks, 128, 0, f->stream>>>(*f);
    } else {
        ok = ok && upload(f, f->forward, s->forward, m * sizeof(int));
    }
    if (!ok || !checked(cudaGetLastError()) || !checked(cudaStreamSynchronize(f->stream))) {
        close_flow(f);
        return NULL;
    }
    return f;
}

static int groups(Flow *f, int n) {
    int blocks = 1 + (n - 1) / 128;
    return blocks < f->blocks ? blocks : f->blocks;
}

__global__ void reset_bfs(Counters *c) { c->size = c->distance = c->active = 0; }

static bool bfs(Flow *f, bool source) {
    Counters *c = f->c;
    int *label = source ? f->side : f->label;
    reset_bfs<<<1, 1, 0, f->stream>>>(c);
    roots<<<f->blocks, 128, 0, f->stream>>>(f->terminal, label, f->one, c, source);
    int count = f->n;
    while (count) {
        int *front = f->one, *out = f->two;
        for (int i = 0; i < 8; i++) {
            begin_level<<<1, 1, 0, f->stream>>>(c);
            visit<<<groups(f, count), 128, 0, f->stream>>>(
                front, out, f->first, f->arcs, f->cap, label, c, source);
            std::swap(front, out);
        }
        if (!download(f, &count, &c->size, sizeof(count)))
            return false;
    }
    return true;
}

__global__ void discharge(Flow f) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < f.c->active;
        i += blockDim.x * gridDim.x)
        push_vertex(
            i, f.one, f.two, f.marks, f.first, f.arcs, f.cap, f.terminal, f.label, f.current, f.c);
}

__global__ void heights(Flow f) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < f.c->candidates;
        i += blockDim.x * gridDim.x)
        new_height(i, f.two, f.pending, f.first, f.arcs, f.cap, f.terminal, f.label, f.c);
}

__global__ void activate(Flow f) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < f.c->candidates;
        i += blockDim.x * gridDim.x)
        activate_vertex(i, f.two, f.pending, f.one, f.label, f.first, f.current, f.c);
}

__global__ void tail(Flow f) {
    for (int wave = 0; wave < 16; wave++) {
        if (!f.c->active || f.c->active > 1024)
            return;
        if (!threadIdx.x) {
            f.c->candidates = 0;
            f.c->turn++;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < f.c->active; i += blockDim.x)
            push_vertex(i, f.one, f.two, f.marks, f.first, f.arcs, f.cap, f.terminal, f.label,
                f.current, f.c);
        __syncthreads();
        for (int i = threadIdx.x; i < f.c->candidates; i += blockDim.x)
            new_height(i, f.two, f.pending, f.first, f.arcs, f.cap, f.terminal, f.label, f.c);
        if (!threadIdx.x)
            f.c->active = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < f.c->candidates; i += blockDim.x)
            activate_vertex(i, f.two, f.pending, f.one, f.label, f.first, f.current, f.c);
        __syncthreads();
    }
}

static bool max_flow(Flow *f) {
    Counters *c = f->c;
    for (;;) {
        if (!bfs(f, false) ||
            !checked(cudaMemcpyAsync(f->current, f->first, sizeof(int) * (size_t)f->n,
                cudaMemcpyDeviceToDevice, f->stream)))
            return false;
        start_active<<<f->blocks, 128, 0, f->stream>>>(f->terminal, f->label, f->one, c);
        int active;
        if (!download(f, &active, &c->active, sizeof(active)))
            return false;
        if (!active)
            return true;
        int64_t visited = 0;
        for (int round = 0; round < 64 && active && (round < 2 || visited < f->n); round++) {
            visited += (int64_t)active * (active <= 1024 ? 16 : 8);
            if (active <= 1024) {
                tail<<<1, 256, 0, f->stream>>>(*f);
            } else {
                int blocks = groups(f, active);
                for (int i = 0; i < 8; i++) {
                    begin_pass<<<1, 1, 0, f->stream>>>(c);
                    discharge<<<blocks, 128, 0, f->stream>>>(*f);
                    heights<<<blocks, 128, 0, f->stream>>>(*f);
                    if (!checked(cudaMemsetAsync(&c->active, 0, sizeof(int), f->stream)))
                        return false;
                    activate<<<blocks, 128, 0, f->stream>>>(*f);
                }
            }
            if (!download(f, &active, &c->active, sizeof(active)))
                return false;
        }
    }
}

__device__ long long penalty(long long r, int up, int dn) { return r >= 0 ? r * up : -r * dn; }

__global__ void build_cut(Flow f, int delta) {
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < f.m; t += blockDim.x * gridDim.x) {
        int p = f.p[t], q = f.q[t], up = f.up[t], dn = f.down[t];
        long long r = (long long)f.x[q] - f.x[p] - f.k[t];
        long long base = penalty(r, up, dn);
        long long e01 = penalty(r + delta, up, dn) - base, e10 = penalty(r - delta, up, dn) - base;
        long long u = e01 < 0 ? e01 : e10 < 0 ? -e10 : 0;
        int a = f.forward[t];
        if (up < 0 || dn < 0 || e01 + e10 > INT_MAX) {
            atomicExch(&f.c->invalid, 1);
            continue;
        }
        f.cap[a] = (int)(e10 + u);
        f.cap[f.arcs[a].y] = (int)(e01 - u);
        atomicAdd((Count *)(f.terminal + p), (Count)u);
        atomicAdd((Count *)(f.terminal + q), (Count)-u);
    }
}

__global__ void offer(Flow f) {
    Count sum = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < f.n; i += blockDim.x * gridDim.x)
        if (f.terminal[i] > 0)
            sum += f.terminal[i];
    if (sum)
        atomicAdd(&f.c->offered, sum);
}

__global__ void sides(Flow f) {
    int source = 0, sink = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < f.n; i += blockDim.x * gridDim.x) {
        int side = f.side[i] < f.n ? 1 : f.label[i] < f.n ? -1 : 0;
        f.side[i] = side;
        source += side == 1;
        sink += side == -1;
    }
    atomicAdd(&f.c->source, source);
    atomicAdd(&f.c->sink, sink);
}

__global__ void kink(Flow f, int direction) {
    int jump = INT_MAX;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < f.m; t += blockDim.x * gridDim.x) {
        int p = f.p[t], q = f.q[t];
        int shift = direction * ((f.side[q] == direction) - (f.side[p] == direction));
        long long r = (long long)f.x[q] - f.x[p] - f.k[t];
        if (r * shift < 0 && llabs(r) < jump)
            jump = (int)llabs(r);
    }
    atomicMin(&f.c->jump, jump);
}

__global__ void move_cut(Flow f, int side, int delta) {
    Count moved = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < f.n; i += blockDim.x * gridDim.x)
        if (f.side[i] == side) {
            long long x = (long long)f.x[i] + delta;
            if (x < INT_MIN || x > INT_MAX)
                atomicExch(&f.c->invalid, 1);
            f.x[i] = (int)x;
            moved++;
        }
    atomicAdd(&f.c->moved, moved);
}

__global__ void certificate(Flow f) {
    Count energy = 0;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < f.m; t += blockDim.x * gridDim.x) {
        int p = f.p[t], q = f.q[t], a = f.forward[t], cap = f.cap[a];
        long long r = (long long)f.x[q] - f.x[p] - f.k[t];
        long long phi = r > 0 ? f.up[t] : r < 0 ? -(long long)f.down[t] : cap - f.down[t];
        if (!r &&
            (cap < 0 || f.cap[f.arcs[a].y] < 0 ||
                (long long)cap + f.cap[f.arcs[a].y] != (long long)f.up[t] + f.down[t]))
            atomicExch(&f.c->invalid, 1);
        atomicAdd((Count *)(f.terminal + p), (Count)phi);
        atomicAdd((Count *)(f.terminal + q), (Count)-phi);
        energy += penalty(r, f.up[t], f.down[t]);
    }
    atomicAdd(&f.c->energy, energy);
}

static int64_t minimize(Flow *f, int step, int64_t *log) {
    int64_t cuts = 0, moved = 0;
    for (step = step < 1 ? 1 : step;; step = step / 2 > 1 ? step / 2 : 1) {
        int quiet = 0;
        for (int direction = 1;; direction = step == 1 ? 1 : -direction) {
            Counters c = {};
            c.n = f->n;
            c.jump = INT_MAX;
            if (!upload(f, f->c, &c, sizeof(c)) ||
                !checked(
                    cudaMemsetAsync(f->terminal, 0, (size_t)f->n * sizeof(long long), f->stream)) ||
                !checked(cudaMemsetAsync(f->marks, 0, (size_t)f->n * sizeof(int), f->stream)))
                return -1;
            int delta = step * direction;
            build_cut<<<f->blocks, 128, 0, f->stream>>>(*f, delta);
            offer<<<f->blocks, 128, 0, f->stream>>>(*f);
            if (!download(f, &c, f->c, sizeof(c)) || c.invalid)
                return -1;
            if (c.offered && (!max_flow(f) || !download(f, &c, f->c, sizeof(c))))
                return -1;
            cuts++;
            if (c.flow == c.offered) {
                if (step == 1) {
                    if (!checked(cudaMemsetAsync(
                            f->terminal, 0, (size_t)f->n * sizeof(long long), f->stream)) ||
                        !checked(cudaMemsetAsync(&f->c->offered, 0, sizeof(Count), f->stream)))
                        return -1;
                    certificate<<<f->blocks, 128, 0, f->stream>>>(*f);
                    offer<<<f->blocks, 128, 0, f->stream>>>(*f);
                    if (!download(f, &c, f->c, sizeof(c)) || c.offered || c.invalid)
                        return -1;
                    log[0] = cuts;
                    log[1] = moved;
                    log[2] = c.energy;
                    return cuts;
                }
                if (++quiet == 2)
                    break;
                continue;
            }
            if (!bfs(f, true))
                return -1;
            sides<<<f->blocks, 128, 0, f->stream>>>(*f);
            int side = 1;
            if (step == 1) {
                if (!download(f, &c, f->c, sizeof(c)))
                    return -1;
                side = c.sink < c.source ? -1 : 1;
                kink<<<f->blocks, 128, 0, f->stream>>>(*f, side);
                if (!download(f, &c, f->c, sizeof(c)) || c.jump == INT_MAX)
                    return -1;
                delta = side * c.jump;
            }
            move_cut<<<f->blocks, 128, 0, f->stream>>>(*f, side, delta);
            if (!download(f, &c, f->c, sizeof(c)) || !c.moved || c.invalid)
                return -1;
            moved += (step == 1 ? c.jump : 1) * (int64_t)c.moved;
            quiet = 0;
        }
    }
}

static int64_t solve(void *opaque, const int *up, const int *dn, int *x, int step, int64_t *log) {
    Flow *f = (Flow *)opaque;
    if (!upload(f, f->x, x, (size_t)f->n * sizeof(int)) ||
        !upload(f, f->up, up, (size_t)f->m * sizeof(int)) ||
        !upload(f, f->down, dn, (size_t)f->m * sizeof(int)))
        return -1;
    int64_t cuts = minimize(f, step, log);
    return cuts >= 0 && download(f, x, f->x, (size_t)f->n * sizeof(int)) ? cuts : -1;
}

__global__ void reweight(Flow f, const int *up, const int *dn, uint64_t seed, uint64_t start) {
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < f.m; t += gridDim.x * blockDim.x) {
        uint64_t z = seed + (start + t + 1) * UINT64_C(0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        double u = (((z ^ (z >> 31)) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double mul = 0.25 + 0.75 * (-log(u));
        f.up[t] = __double2int_rn(fmin(1000000.0, fmax(1.0, up[t] * mul)));
        f.down[t] = __double2int_rn(fmin(1000000.0, fmax(1.0, dn[t] * mul)));
    }
}

__global__ void tally(Flow f, int *votes) {
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < f.m; t += gridDim.x * blockDim.x)
        if ((long long)f.x[f.q[t]] - f.x[f.p[t]] == f.k[t])
            atomicAdd(votes + t, 1);
}

static size_t draw_bytes(const Flow *f) {
    return 256 + sizeof(long long) * (size_t)f->n +
        sizeof(int) * (8 * (size_t)f->n + 4 * (size_t)f->m);
}

static Flow *draw_flow(const Flow *base) {
    Flow *f = (Flow *)malloc(sizeof(*f));
    if (!f)
        return nullptr;
    *f = *base;
    f->arena = nullptr;
    f->stream = nullptr;
    if (!checked(cudaStreamCreateWithFlags(&f->stream, cudaStreamNonBlocking)) ||
        !checked(cudaMalloc(&f->arena, draw_bytes(f)))) {
        close_flow(f);
        return nullptr;
    }
    size_t n = f->n, m = f->m;
    f->c = (Counters *)f->arena;
    f->terminal = (long long *)((char *)f->arena + 256);
    f->cap = (int *)(f->terminal + n);
    f->up = f->cap + 2 * m;
    f->down = f->up + m;
    f->label = f->down + m;
    f->one = f->label + n;
    f->two = f->one + n;
    f->marks = f->two + n;
    f->pending = f->marks + n;
    f->current = f->pending + n;
    f->side = f->current + n;
    f->x = f->side + n;
    return f;
}

struct DrawJob {
    Flow *f;
    int *saved, *up, *dn, *votes;
    int lane, lanes, count, device;
    uint64_t seed;
    bool ok;
};

static void *run_draws(void *opaque) {
    DrawJob &job = *(DrawJob *)opaque;
    Flow *f = job.f;
    job.ok = checked(cudaSetDevice(job.device));
    for (int d = job.lane; job.ok && d < job.count; d += job.lanes) {
        int64_t log[3] = {};
        job.ok = checked(cudaMemcpyAsync(
            f->x, job.saved, (size_t)f->n * sizeof(int), cudaMemcpyDeviceToDevice, f->stream));
        if (!job.ok)
            break;
        reweight<<<f->blocks, 128, 0, f->stream>>>(
            *f, job.up, job.dn, job.seed, (uint64_t)d * f->m);
        job.ok = checked(cudaGetLastError()) && minimize(f, 8, log) >= 0;
        if (job.ok)
            tally<<<f->blocks, 128, 0, f->stream>>>(*f, job.votes);
    }
    job.ok = job.ok && checked(cudaGetLastError()) && checked(cudaStreamSynchronize(f->stream));
    return nullptr;
}

static int draws(void *opaque, int count, uint64_t seed, int *votes) {
    Flow *f = (Flow *)opaque;
    size_t nb = (size_t)f->n * sizeof(int), mb = (size_t)f->m * sizeof(int);
    int *saved = nullptr, device;
    if (!checked(cudaGetDevice(&device)) || !checked(cudaMalloc(&saved, nb + 3 * mb)))
        return -1;
    int *up = saved + f->n, *dn = up + f->m, *sum = dn + f->m;
    bool ok = checked(cudaMemcpyAsync(saved, f->x, nb, cudaMemcpyDeviceToDevice, f->stream)) &&
        checked(cudaMemcpyAsync(up, f->up, mb, cudaMemcpyDeviceToDevice, f->stream)) &&
        checked(cudaMemcpyAsync(dn, f->down, mb, cudaMemcpyDeviceToDevice, f->stream)) &&
        checked(cudaMemsetAsync(sum, 0, mb, f->stream)) &&
        checked(cudaStreamSynchronize(f->stream));
    constexpr int limit = 4;
    DrawJob jobs[limit] = {};
    pthread_t threads[limit];
    bool running[limit] = {};
    int lanes = 1;
    jobs[0].f = f;
    size_t free_bytes, total;
    if (ok && count > 1 && f->m >= 262144 && checked(cudaMemGetInfo(&free_bytes, &total))) {
        while (lanes < limit && lanes < count && lanes * draw_bytes(f) <= free_bytes / 2) {
            jobs[lanes].f = draw_flow(f);
            if (!jobs[lanes].f) {
                cudaError_t error = cudaGetLastError();
                ok = error == cudaSuccess || error == cudaErrorMemoryAllocation;
                break;
            }
            lanes++;
        }
    }
    for (int i = 0; ok && i < lanes; i++)
        jobs[i] = {jobs[i].f, saved, up, dn, sum, i, lanes, count, device, seed, false};
    if (ok) {
        printf("CUDA winding: %d seeded draws on %d streams\n", count, lanes);
        for (int i = 1; i < lanes; i++) {
            running[i] = !pthread_create(&threads[i], nullptr, run_draws, jobs + i);
            if (!running[i])
                run_draws(jobs + i);
        }
        run_draws(jobs);
        for (int i = 0; i < lanes; i++) {
            if (running[i])
                pthread_join(threads[i], nullptr);
            ok = ok && jobs[i].ok;
        }
    }
    for (int i = 1; i < lanes; i++)
        close_flow(jobs[i].f);
    ok = ok && checked(cudaMemcpyAsync(f->x, saved, nb, cudaMemcpyDeviceToDevice, f->stream)) &&
        checked(cudaMemcpyAsync(f->up, up, mb, cudaMemcpyDeviceToDevice, f->stream)) &&
        checked(cudaMemcpyAsync(f->down, dn, mb, cudaMemcpyDeviceToDevice, f->stream)) &&
        download(f, votes, sum, mb);
    bool released = checked(cudaFree(saved));
    return ok && released ? 0 : -1;
}

extern "C" const HxLevelBackend *hx_flow_backend(void) {
    static const HxLevelBackend api = {open_flow, solve, draws, close_flow};
    return &api;
}
