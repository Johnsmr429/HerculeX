#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "../stitch_backend.h"
#include "stitch_source.h"

enum { UNITS = 64 };
enum { P_UNITS, P_CELLS, P_SEAMS, P_RAYS, P_EDGES, P_LABELS, P_BRIDGES, P_ROWS, P_COUNT };

typedef struct {
    int lo[3], dim[3];
} Box;

typedef struct {
    Box box;
    long long cells, items;
    id<MTLBuffer> end, item;
} Cells;

typedef struct {
    int id;
    long long n;
    id<MTLBuffer> spot, wind, piece;
} Unit;

typedef struct {
    Box box;
    float size, lo, hi, reach, normal_reach;
    uint32_t n;
} SeamArgs;

typedef struct {
    Box box;
    float size;
    int32_t every, steps;
    uint32_t samples;
} RayArgs;

typedef struct {
    Box box;
    int32_t stride, reach, fill;
    float gate;
    uint32_t n;
} EdgeArgs;

struct HxStitchDevice {
    char name[256];
    size_t memory;
    int timed;
    long long rounds;
    double since, spent[P_COUNT];
    Unit units[UNITS];
    int nunits;
    size_t unit_bytes;
    long long nodes;
    id<MTLBuffer> row, adj;
    int bridged;
};

static struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> cell_box, cell_count, cell_fill, cell_sort, gather, seam, seam_pack,
        ray, ray_pack, node_gather, edge, label_start, label_hook, label_jump, label_gather, bridge;
    int ready, failed;
} K;

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void lap(HxStitchDevice *g, int phase) {
    double t = now();
    if (phase >= 0)
        g->spent[phase] += t - g->since;
    g->since = t;
}

static id<MTLComputePipelineState> pipeline(id<MTLLibrary> library, NSString *name) {
    NSError *error = nil;
    id<MTLFunction> f = [library newFunctionWithName:name];
    id<MTLComputePipelineState> p =
        f ? [K.device newComputePipelineStateWithFunction:f error:&error] : nil;
    if (!p)
        fprintf(stderr, "stitch: Metal kernel %s: %s\n", name.UTF8String,
            error ? error.localizedDescription.UTF8String : "missing");
    return p;
}

static int kernels(void) {
    if (K.ready || K.failed)
        return K.ready ? 0 : -1;
    K.failed = 1;
    @autoreleasepool {
        K.device = MTLCreateSystemDefaultDevice();
        if (!K.device)
            return -1;
        K.queue = [K.device newCommandQueue];
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        NSError *error = nil;
        NSString *source = [[NSString alloc] initWithBytes:stitch_source
                                                    length:stitch_source_len
                                                  encoding:NSUTF8StringEncoding];
        id<MTLLibrary> library = [K.device newLibraryWithSource:source
                                                        options:options
                                                          error:&error];
        if (!library) {
            fprintf(stderr, "stitch: Metal source: %s\n", error.localizedDescription.UTF8String);
            return -1;
        }
        K.cell_box = pipeline(library, @"k_cell_box");
        K.cell_count = pipeline(library, @"k_cell_count");
        K.cell_fill = pipeline(library, @"k_cell_fill");
        K.cell_sort = pipeline(library, @"k_cell_sort");
        K.gather = pipeline(library, @"k_gather");
        K.seam = pipeline(library, @"k_seam");
        K.seam_pack = pipeline(library, @"k_seam_pack");
        K.ray = pipeline(library, @"k_ray");
        K.ray_pack = pipeline(library, @"k_ray_pack");
        K.node_gather = pipeline(library, @"k_node_gather");
        K.edge = pipeline(library, @"k_edge");
        K.label_start = pipeline(library, @"k_label_start");
        K.label_hook = pipeline(library, @"k_label_hook");
        K.label_jump = pipeline(library, @"k_label_jump");
        K.label_gather = pipeline(library, @"k_label_gather");
        K.bridge = pipeline(library, @"k_bridge");
    }
    if (!K.queue || !K.cell_box || !K.cell_count || !K.cell_fill || !K.cell_sort || !K.gather ||
        !K.seam || !K.seam_pack || !K.ray || !K.ray_pack || !K.node_gather || !K.edge ||
        !K.label_start || !K.label_hook || !K.label_jump || !K.label_gather || !K.bridge)
        return -1;
    K.failed = 0;
    K.ready = 1;
    return 0;
}

static id<MTLBuffer> buffer(size_t bytes) {
    return [K.device newBufferWithLength:bytes ? bytes : 16 options:MTLResourceStorageModeShared];
}

static void run(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, long long n) {
    if (n <= 0)
        return;
    NSUInteger w = p.maxTotalThreadsPerThreadgroup < 256 ? p.maxTotalThreadsPerThreadgroup : 256;
    [e setComputePipelineState:p];
    [e dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
}

static int finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "stitch: Metal: %s\n",
            cb.error ? cb.error.localizedDescription.UTF8String : "command buffer failed");
        return -1;
    }
    return 0;
}

static void args(id<MTLComputeCommandEncoder> e, const void *bytes, size_t size, int at) {
    [e setBytes:bytes length:size atIndex:(NSUInteger)at];
}

static void bufs(id<MTLComputeCommandEncoder> e, int first, int count, ...) {
    va_list list;
    va_start(list, count);
    for (int k = 0; k < count; k++) {
        id<MTLBuffer> b = va_arg(list, id<MTLBuffer>);
        [e setBuffer:b offset:0 atIndex:(NSUInteger)(first + k)];
    }
    va_end(list);
}

static long long scan(int *a, long long n) {
    long long run = 0;
    for (long long i = 0; i < n; i++) {
        int v = a[i];
        if (v < 0 || run + v > INT_MAX)
            return -1;
        a[i] = (int)run;
        run += v;
    }
    return run;
}

static float above(double v) {
    float f = (float)v;
    if (isfinite(v) && (double)f < v)
        f = nextafterf(f, INFINITY);
    return f;
}

static float below(double v) {
    float f = (float)v;
    if (isfinite(v) && (double)f > v)
        f = nextafterf(f, -INFINITY);
    return f;
}

static int cells_build(HxStitchDevice *g, Cells *c, id<MTLBuffer> spot, id<MTLBuffer> tag,
    id<MTLBuffer> order, long long n, float size, double zlo, double zhi) {
    *c = (Cells){0};
    if (n < 1 || n > INT_MAX)
        return -1;
    float frame[4] = {size, above(zlo), below(zhi), tag ? 1.0f : 0.0f};
    uint32_t count = (uint32_t)n;
    id<MTLBuffer> box = buffer(6 * sizeof(int));
    int *b = box.contents;
    b[0] = b[1] = b[2] = INT_MAX;
    b[3] = b[4] = b[5] = INT_MIN;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [K.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        bufs(e, 0, 2, spot, tag ? tag : spot);
        args(e, frame, sizeof(frame), 2);
        bufs(e, 3, 1, box);
        args(e, &count, sizeof(count), 4);
        run(e, K.cell_box, n);
        [e endEncoding];
        if (finish(cb))
            return -1;
    }
    double cells = 1;
    for (int k = 0; k < 3; k++) {
        c->box.lo[k] = b[k];
        c->box.dim[k] = b[3 + k] >= b[k] ? b[3 + k] - b[k] + 1 : 0;
        cells *= (double)c->box.dim[k];
    }
    if (cells > 2.0e9 || cells * 4.0 > 0.35 * (double)g->memory)
        return -1;
    c->cells = (long long)cells;
    c->end = buffer((size_t)(c->cells + 1) * sizeof(int));
    id<MTLBuffer> cell = buffer((size_t)n * sizeof(int));
    if (!c->end || !cell)
        return -1;
    memset(c->end.contents, 0, (size_t)(c->cells + 1) * sizeof(int));
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [K.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        bufs(e, 0, 2, spot, tag ? tag : spot);
        args(e, frame, sizeof(frame), 2);
        args(e, &c->box, sizeof(c->box), 3);
        args(e, &count, sizeof(count), 4);
        bufs(e, 5, 2, cell, c->end);
        run(e, K.cell_count, n);
        [e endEncoding];
        if (finish(cb))
            return -1;
    }
    c->items = scan(c->end.contents, c->cells + 1);
    if (c->items < 0)
        return -1;
    id<MTLBuffer> loose = buffer((size_t)c->items * sizeof(int));
    c->item = buffer((size_t)c->items * sizeof(int));
    if (!loose || !c->item)
        return -1;
    uint32_t sort[2] = {(uint32_t)c->items, order ? 1u : 0u};
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [K.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        bufs(e, 0, 3, cell, c->end, loose);
        args(e, &count, sizeof(count), 3);
        run(e, K.cell_fill, n);
        bufs(e, 0, 5, cell, c->end, loose, order ? order : cell, c->item);
        args(e, sort, sizeof(sort), 5);
        run(e, K.cell_sort, c->items);
        [e endEncoding];
        if (finish(cb))
            return -1;
    }
    return 0;
}

static HxStitchDevice *metal_open(void) {
    if (kernels())
        return NULL;
    HxStitchDevice *g = calloc(1, sizeof(HxStitchDevice));
    if (!g)
        return NULL;
    g->memory = (size_t)K.device.recommendedMaxWorkingSetSize;
    snprintf(g->name, sizeof(g->name), "%.200s Metal, %.1f GB working set",
        K.device.name.UTF8String, (double)g->memory / 1073741824.0);
    return g;
}

static const char *metal_name(const HxStitchDevice *g) { return g->name; }

static void metal_timed(HxStitchDevice *g) { g->timed = 1; }

static void metal_report(const HxStitchDevice *g) {
    const double *t = g->spent;
    printf("stitch: GPU seconds units %.2f cells %.2f seams %.2f rays %.2f edges %.2f labels "
           "%.2f (%lld rounds) bridges %.2f rows %.2f\n",
        t[P_UNITS], t[P_CELLS], t[P_SEAMS], t[P_RAYS], t[P_EDGES], t[P_LABELS], g->rounds,
        t[P_BRIDGES], t[P_ROWS]);
}

static void unit_free(HxStitchDevice *g, int at) {
    Unit *u = g->units + at;
    g->unit_bytes -= (size_t)u->n * 32;
    u->spot = u->wind = u->piece = nil;
    g->units[at] = g->units[--g->nunits];
    g->units[g->nunits].spot = g->units[g->nunits].wind = g->units[g->nunits].piece = nil;
}

static void metal_units_drop(HxStitchDevice *g) {
    while (g->nunits > 0)
        unit_free(g, g->nunits - 1);
}

static Unit *unit_find(HxStitchDevice *g, int id) {
    for (int i = 0; i < g->nunits; i++)
        if (g->units[i].id == id)
            return g->units + i;
    return NULL;
}

static int metal_unit(HxStitchDevice *g, int32_t unit, const StitchSurfel *surfels,
    const int32_t *piece, int64_t count) {
    if (unit_find(g, unit))
        return 0;
    if (count < 1 || count > INT_MAX)
        return -1;
    size_t need = (size_t)count * 32;
    for (;;) {
        int oldest = -1;
        for (int i = 0; i < g->nunits; i++)
            if (g->units[i].id < unit - 1 && (oldest < 0 || g->units[i].id < g->units[oldest].id))
                oldest = i;
        if (oldest < 0 || (g->nunits < UNITS && g->unit_bytes + need <= g->memory / 4))
            break;
        unit_free(g, oldest);
    }
    if (g->nunits == UNITS)
        return -1;
    lap(g, -1);
    Unit u = {unit, count, buffer((size_t)count * sizeof(StitchSpot)),
        buffer((size_t)count * sizeof(int)), buffer((size_t)count * sizeof(int))};
    if (!u.spot || !u.wind || !u.piece)
        return -1;
    StitchSpot *spot = u.spot.contents;
    int *wind = u.wind.contents;
    memcpy(u.piece.contents, piece, (size_t)count * sizeof(int));
    dispatch_apply((size_t)(count + 65535) / 65536,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
          int64_t lo = (int64_t)b * 65536, hi = lo + 65536 < count ? lo + 65536 : count;
          for (int64_t i = lo; i < hi; i++) {
              spot[i] = surfels[i].spot;
              wind[i] = surfels[i].winding;
          }
        });
    g->units[g->nunits++] = u;
    g->unit_bytes += need;
    lap(g, P_UNITS);
    return 0;
}

static void gathered(id<MTLComputeCommandEncoder> e, Unit *u, Cells *c, id<MTLBuffer> sspot,
    id<MTLBuffer> swind, id<MTLBuffer> spiece) {
    uint32_t items = (uint32_t)c->items;
    bufs(e, 0, 7, u->spot, u->wind, u->piece, c->item, sspot, swind, spiece);
    args(e, &items, sizeof(items), 7);
    run(e, K.gather, c->items);
}

static int64_t metal_seam(HxStitchDevice *g, int32_t unit_a, int32_t unit_b, double lo, double hi,
    float reach, float normal_reach, StitchSeamHit **hits) {
    Unit *a = unit_find(g, unit_a), *b = unit_find(g, unit_b);
    *hits = NULL;
    if (!a || !b)
        return -1;
    Cells c;
    lap(g, -1);
    if (cells_build(g, &c, a->spot, a->piece, nil, a->n, 12.0f, lo - 4.0, hi + 4.0))
        return -1;
    lap(g, P_CELLS);
    long long n = b->n;
    id<MTLBuffer> sspot = buffer((size_t)c.items * sizeof(StitchSpot));
    id<MTLBuffer> swind = buffer((size_t)c.items * sizeof(int));
    id<MTLBuffer> spiece = buffer((size_t)c.items * sizeof(int));
    id<MTLBuffer> hit = buffer((size_t)n * sizeof(int));
    id<MTLBuffer> dist = buffer((size_t)n * sizeof(float));
    id<MTLBuffer> tie = buffer((size_t)n * sizeof(int));
    id<MTLBuffer> keep = buffer((size_t)(n + 1) * sizeof(int));
    if (!sspot || !swind || !spiece || !hit || !dist || !tie || !keep)
        return -1;
    memset(keep.contents, 0, (size_t)(n + 1) * sizeof(int));
    SeamArgs s = {c.box, 12.0f, above(lo), below(hi), reach, normal_reach, (uint32_t)n};
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [K.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        gathered(e, a, &c, sspot, swind, spiece);
        bufs(e, 0, 7, b->spot, b->piece, sspot, swind, spiece, c.item, c.end);
        args(e, &s, sizeof(s), 7);
        bufs(e, 8, 4, hit, dist, tie, keep);
        run(e, K.seam, n);
        [e endEncoding];
        if (finish(cb))
            return -1;
    }
    long long kept = scan(keep.contents, n + 1);
    if (kept < 0)
        return -1;
    id<MTLBuffer> out = buffer((size_t)kept * sizeof(StitchSeamHit));
    StitchSeamHit *host = malloc((size_t)(kept ? kept : 1) * sizeof(StitchSeamHit));
    if (!out || !host) {
        free(host);
        return -1;
    }
    uint32_t count = (uint32_t)n;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [K.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        bufs(e, 0, 5, hit, dist, tie, keep, out);
        args(e, &count, sizeof(count), 5);
        run(e, K.seam_pack, n);
        [e endEncoding];
        if (finish(cb)) {
            free(host);
            return -1;
        }
    }
    memcpy(host, out.contents, (size_t)kept * sizeof(StitchSeamHit));
    lap(g, P_SEAMS);
    *hits = host;
    return kept;
}

static int64_t metal_rays(
    HxStitchDevice *g, int32_t unit, int32_t every, double reach, StitchRayHit **hits) {
    Unit *u = unit_find(g, unit);
    *hits = NULL;
    if (!u || every < 1)
        return -1;
    Cells c;
    long long samples = (u->n + every - 1) / every;
    int steps = 0;
    for (double t = 4.0; t <= reach; t += 2.0)
        steps++;
    lap(g, -1);
    if (cells_build(g, &c, u->spot, u->piece, nil, u->n, 6.0f, -HUGE_VAL, HUGE_VAL))
        return -1;
    lap(g, P_CELLS);
    id<MTLBuffer> sspot = buffer((size_t)c.items * sizeof(StitchSpot));
    id<MTLBuffer> swind = buffer((size_t)c.items * sizeof(int));
    id<MTLBuffer> spiece = buffer((size_t)c.items * sizeof(int));
    id<MTLBuffer> hit = buffer((size_t)samples * sizeof(int));
    id<MTLBuffer> tie = buffer((size_t)samples * sizeof(int));
    id<MTLBuffer> keep = buffer((size_t)(samples + 1) * sizeof(int));
    if (!sspot || !swind || !spiece || !hit || !tie || !keep)
        return -1;
    memset(keep.contents, 0, (size_t)(samples + 1) * sizeof(int));
    RayArgs r = {c.box, 6.0f, every, steps, (uint32_t)samples};
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [K.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        gathered(e, u, &c, sspot, swind, spiece);
        bufs(e, 0, 7, u->spot, u->piece, sspot, swind, spiece, c.item, c.end);
        args(e, &r, sizeof(r), 7);
        bufs(e, 8, 3, hit, tie, keep);
        run(e, K.ray, samples);
        [e endEncoding];
        if (finish(cb))
            return -1;
    }
    long long kept = scan(keep.contents, samples + 1);
    if (kept < 0)
        return -1;
    id<MTLBuffer> out = buffer((size_t)kept * sizeof(StitchRayHit));
    StitchRayHit *host = malloc((size_t)(kept ? kept : 1) * sizeof(StitchRayHit));
    if (!out || !host) {
        free(host);
        return -1;
    }
    uint32_t pack[2] = {(uint32_t)samples, (uint32_t)every};
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [K.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        bufs(e, 0, 4, hit, tie, keep, out);
        args(e, pack, sizeof(pack), 4);
        run(e, K.ray_pack, samples);
        [e endEncoding];
        if (finish(cb)) {
            free(host);
            return -1;
        }
    }
    memcpy(host, out.contents, (size_t)kept * sizeof(StitchRayHit));
    lap(g, P_RAYS);
    *hits = host;
    return kept;
}

static void metal_emit_close(HxStitchDevice *g) {
    g->row = g->adj = nil;
    g->nodes = 0;
    g->bridged = 0;
}

static void edge_pass(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p,
    id<MTLBuffer> spot, id<MTLBuffer> phi, id<MTLBuffer> sheet, id<MTLBuffer> sspot,
    id<MTLBuffer> sphi, id<MTLBuffer> ssheet, Cells *c, const EdgeArgs *a, id<MTLBuffer> row,
    id<MTLBuffer> out, id<MTLBuffer> unsure) {
    bufs(e, 0, 8, spot, phi, sheet, sspot, sphi, ssheet, c->item, c->end);
    args(e, a, sizeof(*a), 8);
    bufs(e, 9, 3, row, out, unsure);
    run(e, p, a->n);
}

static int metal_emit_open(HxStitchDevice *g, int64_t nodes, int32_t sheets,
    const int64_t *sheet_first, const StitchSurfel *const *sheet_nodes, const int32_t *order,
    int32_t stride, int32_t curl, int32_t bridge, double phi_gate, int32_t *label, int32_t **pairs,
    int64_t *pair_count) {
    *pairs = NULL;
    *pair_count = 0;
    if (nodes < 1 || nodes > INT_MAX - 1 || stride < 1 || g->row)
        return -1;
    lap(g, -1);
    id<MTLBuffer> spot = buffer((size_t)nodes * sizeof(StitchSpot));
    id<MTLBuffer> phi = buffer((size_t)nodes * 2 * sizeof(float));
    id<MTLBuffer> sheet = buffer((size_t)nodes * sizeof(int));
    id<MTLBuffer> dorder = buffer((size_t)nodes * sizeof(int));
    if (!spot || !phi || !sheet || !dorder)
        return -1;
    StitchSpot *hs = spot.contents;
    float *hp = phi.contents;
    int *hsheet = sheet.contents;
    memcpy(dorder.contents, order, (size_t)nodes * sizeof(int));
    dispatch_apply(
        (size_t)sheets, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t s) {
          for (int64_t i = sheet_first[s]; i < sheet_first[s + 1]; i++) {
              const StitchSurfel *src = sheet_nodes[s] + (i - sheet_first[s]);
              double p = stitch_phi(src->theta, src->winding, curl);
              float h = (float)p;
              hs[i] = src->spot;
              hp[2 * i] = h;
              hp[2 * i + 1] = (float)(p - (double)h);
              hsheet[i] = (int)s;
          }
        });
    Cells c;
    if (cells_build(g, &c, spot, nil, dorder, nodes, (float)stride, -HUGE_VAL, HUGE_VAL))
        return -1;
    lap(g, P_CELLS);
    uint32_t n = (uint32_t)nodes;
    id<MTLBuffer> sspot = buffer((size_t)nodes * sizeof(StitchSpot));
    id<MTLBuffer> sphi = buffer((size_t)nodes * 2 * sizeof(float));
    id<MTLBuffer> ssheet = buffer((size_t)nodes * sizeof(int));
    id<MTLBuffer> row = buffer((size_t)(nodes + 1) * sizeof(int));
    id<MTLBuffer> unsure = buffer(sizeof(int));
    if (!sspot || !sphi || !ssheet || !row || !unsure)
        return -1;
    memset(row.contents, 0, (size_t)(nodes + 1) * sizeof(int));
    *(int *)unsure.contents = 0;
    EdgeArgs ea = {c.box, stride, bridge, 0, (float)phi_gate, n};
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [K.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        bufs(e, 0, 7, spot, phi, sheet, c.item, sspot, sphi, ssheet);
        args(e, &n, sizeof(n), 7);
        run(e, K.node_gather, nodes);
        edge_pass(e, K.edge, spot, phi, sheet, sspot, sphi, ssheet, &c, &ea, row, row, unsure);
        [e endEncoding];
        if (finish(cb))
            return -1;
    }
    long long edges = scan(row.contents, nodes + 1);
    if (edges < 0 || *(int *)unsure.contents)
        return -1;
    id<MTLBuffer> adj = buffer((size_t)edges * sizeof(int));
    id<MTLBuffer> dlabel = buffer((size_t)nodes * sizeof(int));
    id<MTLBuffer> slabel = buffer((size_t)nodes * sizeof(int));
    id<MTLBuffer> changed = buffer(sizeof(int));
    id<MTLBuffer> count = buffer((size_t)(nodes + 1) * sizeof(int));
    if (!adj || !dlabel || !slabel || !changed || !count)
        return -1;
    ea.fill = 1;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [K.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        edge_pass(e, K.edge, spot, phi, sheet, sspot, sphi, ssheet, &c, &ea, row, adj, unsure);
        bufs(e, 0, 1, dlabel);
        args(e, &n, sizeof(n), 1);
        run(e, K.label_start, nodes);
        [e endEncoding];
        if (finish(cb))
            return -1;
    }
    lap(g, P_EDGES);
    for (int moved = 1; moved;) {
        g->rounds++;
        *(int *)changed.contents = 0;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [K.queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            bufs(e, 0, 4, row, adj, dlabel, changed);
            args(e, &n, sizeof(n), 4);
            run(e, K.label_hook, nodes);
            bufs(e, 0, 1, dlabel);
            args(e, &n, sizeof(n), 1);
            run(e, K.label_jump, nodes);
            [e endEncoding];
            if (finish(cb))
                return -1;
        }
        moved = *(int *)changed.contents;
    }
    lap(g, P_LABELS);
    memset(count.contents, 0, (size_t)(nodes + 1) * sizeof(int));
    ea.fill = 0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [K.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        bufs(e, 0, 3, dlabel, c.item, slabel);
        args(e, &n, sizeof(n), 3);
        run(e, K.label_gather, nodes);
        bufs(e, 12, 2, dlabel, slabel);
        edge_pass(
            e, K.bridge, spot, phi, sheet, sspot, sphi, ssheet, &c, &ea, count, count, unsure);
        [e endEncoding];
        if (finish(cb))
            return -1;
    }
    long long found = scan(count.contents, nodes + 1);
    if (found < 0 || *(int *)unsure.contents)
        return -1;
    id<MTLBuffer> dpairs = buffer((size_t)found * 2 * sizeof(int));
    int32_t *host = malloc((size_t)(found ? found : 1) * 2 * sizeof(int32_t));
    if (!dpairs || !host) {
        free(host);
        return -1;
    }
    ea.fill = 1;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [K.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        bufs(e, 12, 2, dlabel, slabel);
        edge_pass(
            e, K.bridge, spot, phi, sheet, sspot, sphi, ssheet, &c, &ea, count, dpairs, unsure);
        [e endEncoding];
        if (finish(cb)) {
            free(host);
            return -1;
        }
    }
    if (*(int *)unsure.contents) {
        free(host);
        return -1;
    }
    memcpy(host, dpairs.contents, (size_t)found * 2 * sizeof(int));
    memcpy(label, dlabel.contents, (size_t)nodes * sizeof(int));
    g->row = row;
    g->adj = adj;
    g->nodes = nodes;
    lap(g, P_BRIDGES);
    *pairs = host;
    *pair_count = found;
    return 0;
}

static int metal_emit_bridges(
    HxStitchDevice *g, const int32_t *from, const int32_t *to, int64_t count) {
    if (!g->row || g->bridged)
        return -1;
    g->bridged = 1;
    return 0;
}

static int metal_emit_rows(
    HxStitchDevice *g, const int32_t *nodes, int64_t count, int64_t *first, int32_t **to) {
    *to = NULL;
    if (!g->row || count < 1)
        return -1;
    lap(g, -1);
    const int *row = g->row.contents, *adj = g->adj.contents;
    int64_t total = 0;
    for (int64_t k = 0; k < count; k++) {
        first[k] = total;
        total += row[nodes[k] + 1] - row[nodes[k]];
    }
    first[count] = total;
    if (total > INT_MAX)
        return -1;
    int32_t *host = malloc((size_t)(total ? total : 1) * sizeof(int32_t));
    if (!host)
        return -1;
    dispatch_apply((size_t)(count + 4095) / 4096,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
          int64_t lo = (int64_t)b * 4096, hi = lo + 4096 < count ? lo + 4096 : count;
          for (int64_t k = lo; k < hi; k++)
              memcpy(host + first[k], adj + row[nodes[k]],
                  (size_t)(row[nodes[k] + 1] - row[nodes[k]]) * sizeof(int32_t));
        });
    *to = host;
    lap(g, P_ROWS);
    return 0;
}

static void metal_close(HxStitchDevice *g) {
    if (!g)
        return;
    metal_units_drop(g);
    metal_emit_close(g);
    free(g);
}

const HxStitchBackend *hx_stitch_backend(void) {
    static HxStitchBackend api = {metal_open, metal_close, metal_name, metal_timed, metal_report,
        metal_unit, metal_units_drop, metal_seam, metal_rays, metal_emit_open, metal_emit_bridges,
        NULL, metal_emit_rows, metal_emit_close, 8000000};
    static dispatch_once_t once;
    dispatch_once(&once, ^{
      double bytes = (double)sysconf(_SC_PHYS_PAGES) * sysconf(_SC_PAGE_SIZE);
      if (bytes > 0 && bytes <= 24 * 0x1p30)
          api.batch_surfels = 4000000;
    });
    return &api;
}
