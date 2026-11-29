#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#include <unistd.h>

#include "../crest_backend.h"
#include "crest_tile.h"
#include "crest_source.h"

enum { HALF = 12 };

typedef struct {
    int64_t cell;
    int32_t idx;
    float depth;
} BinEntry;

static struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> fused, blur_x, blur_y, blur_z, half_accum, score, prepare,
        gather_need, core_normal, crest_mark, crest_fill, eig;
    id<MTLBuffer> tile, full[4], half[HALF], need, list, cand, nx, ny, nz, mark, kernels, centre,
        counters, flags, cnt, first, fill, pts, hcentre, eflags;
    HxCrestConfig s;
    int tZ, tY, tX, ncell, slab_pz0, slab_tZ, band_y;
    size_t core_cap, pts_cap;
    const uint8_t *planes;
    double *centres;
    int32_t *nsurf;
    HxCrestSurfel *stmp, *host_out;
    size_t stmp_cap, host_cap;
    HxCrestStats stats;
} M;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static double phase[7], phase_from;

static void phase_mark(int k) {
    double t = now();
    phase[k] += t - phase_from;
    phase_from = t;
}

static void jacobi3_top(
    double a00, double a11, double a22, double a01, double a02, double a12, float out[3]) {
    double m[3][3] = {{a00, a01, a02}, {a01, a11, a12}, {a02, a12, a22}};
    double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int sw = 0; sw < 16; sw++) {
        double off = fabs(m[0][1]) + fabs(m[0][2]) + fabs(m[1][2]);
        if (off < 1e-18)
            break;
        for (int p = 0; p < 2; p++)
            for (int q = p + 1; q < 3; q++) {
                if (fabs(m[p][q]) < 1e-20)
                    continue;
                double th = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
                double t = (th >= 0 ? 1.0 : -1.0) / (fabs(th) + sqrt(th * th + 1.0));
                double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
                for (int k = 0; k < 3; k++) {
                    double x = m[k][p], y = m[k][q];
                    m[k][p] = c * x - s * y;
                    m[k][q] = s * x + c * y;
                }
                for (int k = 0; k < 3; k++) {
                    double x = m[p][k], y = m[q][k];
                    m[p][k] = c * x - s * y;
                    m[q][k] = s * x + c * y;
                }
                for (int k = 0; k < 3; k++) {
                    double x = v[k][p], y = v[k][q];
                    v[k][p] = c * x - s * y;
                    v[k][q] = s * x + c * y;
                }
            }
    }
    int top = 0;
    if (m[1][1] > m[top][top])
        top = 1;
    if (m[2][2] > m[top][top])
        top = 2;
    double nx = v[0][top], ny = v[1][top], nz = v[2][top];
    double l = sqrt(nx * nx + ny * ny + nz * nz);
    if (l > 1e-12) {
        out[0] = (float)(nx / l);
        out[1] = (float)(ny / l);
        out[2] = (float)(nz / l);
    } else {
        out[0] = 1.0f;
        out[1] = 0.0f;
        out[2] = 0.0f;
    }
}

static int bin_depth_cmp(const void *a, const void *b) {
    const BinEntry *x = a, *y = b;
    return (x->depth > y->depth) - (x->depth < y->depth);
}

static id<MTLComputePipelineState> pipeline(id<MTLLibrary> library, NSString *name) {
    NSError *error = nil;
    id<MTLFunction> f = [library newFunctionWithName:name];
    id<MTLComputePipelineState> p =
        f ? [M.device newComputePipelineStateWithFunction:f error:&error] : nil;
    if (!p)
        fprintf(stderr, "trace: Metal kernel %s: %s\n", name.UTF8String,
            error ? error.localizedDescription.UTF8String : "missing");
    return p;
}

static id<MTLBuffer> buffer(size_t bytes) {
    return [M.device newBufferWithLength:bytes ? bytes : 16 options:MTLResourceStorageModeShared];
}

static void run(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, size_t n) {
    if (!n)
        return;
    NSUInteger w = p.maxTotalThreadsPerThreadgroup < 256 ? p.maxTotalThreadsPerThreadgroup : 256;
    [e setComputePipelineState:p];
    [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
}

static int finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "trace: Metal crest: %s\n",
            cb.error ? cb.error.localizedDescription.UTF8String : "command buffer failed");
        return 1;
    }
    return 0;
}

static void blur(id<MTLComputeCommandEncoder> e, id<MTLBuffer> in, id<MTLBuffer> a, id<MTLBuffer> b,
    id<MTLBuffer> out, int Z, int Y, int X, int which, int r) {
    int d[4] = {Z, Y, X, r};
    size_t n = (size_t)Z * Y * X;
    [e setBytes:d length:sizeof(d) atIndex:2];
    [e setBuffer:M.kernels offset:(NSUInteger)which * 65 * sizeof(float) atIndex:3];
    [e setBuffer:in offset:0 atIndex:0];
    [e setBuffer:a offset:0 atIndex:1];
    run(e, M.blur_x, n);
    [e setBuffer:a offset:0 atIndex:0];
    [e setBuffer:b offset:0 atIndex:1];
    run(e, M.blur_y, n);
    [e setBuffer:b offset:0 atIndex:0];
    [e setBuffer:out offset:0 atIndex:1];
    run(e, M.blur_z, n);
}

static void crest_free(void) {
    HxCrestStats stats = M.stats;
    id<MTLDevice> device = M.device;
    id<MTLCommandQueue> queue = M.queue;
    free(M.centres);
    free(M.nsurf);
    free(M.stmp);
    free(M.host_out);
    M.tile = M.need = M.list = M.cand = M.nx = M.ny = M.nz = M.mark = nil;
    M.kernels = M.centre = M.counters = M.flags = M.cnt = M.first = M.fill = M.pts = nil;
    M.hcentre = M.eflags = nil;
    for (int i = 0; i < 4; i++)
        M.full[i] = nil;
    for (int i = 0; i < HALF; i++)
        M.half[i] = nil;
    M.fused = M.blur_x = M.blur_y = M.blur_z = M.half_accum = M.score = M.prepare = nil;
    M.gather_need = M.core_normal = M.crest_mark = M.crest_fill = M.eig = nil;
    M.centres = NULL;
    M.nsurf = NULL;
    M.stmp = M.host_out = NULL;
    M.stmp_cap = M.host_cap = M.pts_cap = M.core_cap = 0;
    M.planes = NULL;
    M.slab_tZ = 0;
    M.stats = stats;
    M.device = device;
    M.queue = queue;
}

static int crest_open(void) {
    if (!M.device) {
        M.device = MTLCreateSystemDefaultDevice();
        if (!M.device)
            return -1;
        M.queue = [M.device newCommandQueue];
    }
    return M.queue ? 0 : -1;
}

static int crest_begin(const HxCrestConfig *setup, int borrowed) {
    if (borrowed || crest_open())
        return -1;
    crest_free();
    memset(&M.stats, 0, sizeof(M.stats));
    M.s = *setup;
    const HxCrestConfig *s = &M.s;
    int span_z = s->tile_z + 2 * s->tile_pad, span_yx = s->tile_yx + 2 * s->tile_pad;
    M.tZ = span_z < s->Z ? span_z : s->Z;
    M.tY = span_yx < s->Y ? span_yx : s->Y;
    M.tX = span_yx < s->X ? span_yx : s->X;
    size_t vox = (size_t)M.tZ * M.tY * M.tX;
    size_t hvox = (size_t)((M.tZ + 1) / 2) * ((M.tY + 1) / 2) * ((M.tX + 1) / 2);
    int cells_z = (s->tile_z + s->stride - 1) / s->stride;
    int cells_yx = (s->tile_yx + s->stride - 1) / s->stride;
    size_t ncell = (size_t)cells_z * cells_yx * cells_yx;
    size_t core = (size_t)MIN(s->Z, s->tile_z) * MIN(s->Y, s->tile_yx) * MIN(s->X, s->tile_yx);
    if (vox >= (size_t)1 << 31 || ncell >= (size_t)1 << 28 || s->min_cell_pts < 1 || s->r_sm > 32 ||
        s->r_hs > 32 || s->r_hj > 32)
        return -1;
    @autoreleasepool {
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        NSError *error = nil;
        NSString *source = [[NSString alloc] initWithBytes:crest_source
                                                    length:crest_source_len
                                                  encoding:NSUTF8StringEncoding];
        id<MTLLibrary> library = [M.device newLibraryWithSource:source
                                                        options:options
                                                          error:&error];
        if (!library) {
            fprintf(
                stderr, "trace: Metal crest source: %s\n", error.localizedDescription.UTF8String);
            return -1;
        }
        M.fused = pipeline(library, @"fused");
        M.blur_x = pipeline(library, @"blur_x");
        M.blur_y = pipeline(library, @"blur_y");
        M.blur_z = pipeline(library, @"blur_z");
        M.half_accum = pipeline(library, @"half_accum");
        M.score = pipeline(library, @"score");
        M.prepare = pipeline(library, @"prepare");
        M.gather_need = pipeline(library, @"gather_need");
        M.core_normal = pipeline(library, @"core_normal");
        M.crest_mark = pipeline(library, @"crest_mark");
        M.crest_fill = pipeline(library, @"crest_fill");
        M.eig = pipeline(library, @"eig");
    }
    if (!M.fused || !M.blur_x || !M.blur_y || !M.blur_z || !M.half_accum || !M.score ||
        !M.prepare || !M.gather_need || !M.core_normal || !M.crest_mark || !M.crest_fill ||
        !M.eig) {
        crest_free();
        return -1;
    }
    M.ncell = (int)ncell;
    M.core_cap = core;
    M.tile = buffer(vox);
    for (int i = 0; i < 4; i++)
        M.full[i] = buffer(vox * sizeof(float));
    for (int i = 0; i < HALF; i++)
        M.half[i] = buffer(hvox * sizeof(float));
    M.need = buffer(hvox);
    M.list = buffer(hvox * sizeof(uint32_t));
    M.cand = buffer(core);
    M.nx = buffer(core * sizeof(float));
    M.ny = buffer(core * sizeof(float));
    M.nz = buffer(core * sizeof(float));
    M.mark = buffer(core * sizeof(float));
    M.flags = buffer(core * sizeof(uint32_t));
    M.kernels = buffer(3 * 65 * sizeof(float));
    M.centre = buffer((size_t)2 * M.tZ * sizeof(float));
    M.hcentre = buffer((size_t)(M.tZ + 1) / 2 * 4 * sizeof(float));
    M.eflags = buffer(hvox * sizeof(uint32_t));
    M.counters = buffer(4 * sizeof(uint32_t));
    M.cnt = buffer(ncell * sizeof(int32_t));
    M.first = buffer(ncell * sizeof(int32_t));
    M.fill = buffer(ncell * sizeof(int32_t));
    M.centres = malloc((size_t)4 * M.tZ * sizeof(double));
    M.nsurf = malloc(ncell * sizeof(int32_t));
    int ok = M.tile && M.need && M.list && M.cand && M.nx && M.ny && M.nz && M.mark && M.flags &&
        M.kernels && M.centre && M.hcentre && M.eflags && M.counters && M.cnt && M.first &&
        M.fill && M.centres && M.nsurf;
    for (int i = 0; i < 4; i++)
        ok = ok && M.full[i];
    for (int i = 0; i < HALF; i++)
        ok = ok && M.half[i];
    if (!ok) {
        crest_free();
        return -1;
    }
    float *k = M.kernels.contents;
    memcpy(k, s->k_sm, 65 * sizeof(float));
    memcpy(k + 65, s->k_hs, 65 * sizeof(float));
    memcpy(k + 130, s->k_hj, 65 * sizeof(float));
    return 0;
}

static int crest_slab(const uint8_t *planes, int pz0, int tZ, const double *centres) {
    if (!M.tile || tZ > M.tZ)
        return -1;
    int hZ = (tZ + 1) / 2;
    memcpy(M.centres, centres, (size_t)(2 * tZ + 2 * hZ) * sizeof(double));
    M.planes = planes;
    M.band_y = -1;
    M.slab_pz0 = pz0;
    M.slab_tZ = tZ;
    M.stats.bytes += (int64_t)tZ * M.s.Y * M.s.X;
    M.stats.slabs++;
    return 0;
}

typedef struct {
    const CrestTile *t;
    const uint32_t *list;
    uint32_t count;
    const float *j[6];
    float *hn[3];
    const double *cxh, *cyh;
} EigJob;

static void eig_one(const EigJob *e, uint32_t i, float n[3]) {
    const CrestTile *t = e->t;
    uint32_t hplane = (uint32_t)t->hY * t->hX;
    int hz = (int)(i / hplane), hy = (int)((i / t->hX) % t->hY), hx = (int)(i % t->hX);
    jacobi3_top(e->j[0][i], e->j[1][i], e->j[2][i], e->j[3][i], e->j[4][i], e->j[5][i], n);
    double ry = (double)((int64_t)t->y0 + 2 * hy) + 0.5 - e->cyh[hz];
    double rx = (double)((int64_t)t->x0 + 2 * hx) + 0.5 - e->cxh[hz];
    if (n[0] * rx + n[1] * ry < 0.0) {
        n[0] = -n[0];
        n[1] = -n[1];
        n[2] = -n[2];
    }
}

static void eig_chunk(void *arg, size_t chunk) {
    const EigJob *e = arg;
    size_t lo = chunk * 4096, hi = lo + 4096 < e->count ? lo + 4096 : e->count;
    for (size_t k = lo; k < hi; k++) {
        uint32_t i = e->list[k];
        float n[3];
        eig_one(e, i, n);
        e->hn[0][i] = n[0];
        e->hn[1][i] = n[1];
        e->hn[2][i] = n[2];
    }
}

static int64_t eig_wrong;

static void eig_check(const EigJob *e, const uint32_t *list, uint32_t count) {
    uint32_t hvox = (uint32_t)e->t->hZ * e->t->hY * e->t->hX;
    uint8_t *flagged = calloc(hvox, 1);
    for (uint32_t k = 0; k < e->count; k++)
        flagged[e->list[k]] = 1;
    for (uint32_t k = 0; k < count; k++) {
        uint32_t i = list[k];
        if (flagged[i])
            continue;
        float n[3];
        eig_one(e, i, n);
        if (memcmp(&n[0], &e->hn[0][i], 4) || memcmp(&n[1], &e->hn[1][i], 4) ||
            memcmp(&n[2], &e->hn[2][i], 4)) {
            if (eig_wrong < 12)
                fprintf(stderr,
                    "eig: j %.9g %.9g %.9g %.9g %.9g %.9g cpu %.9g %.9g %.9g gpu %.9g %.9g %.9g\n",
                    e->j[0][i], e->j[1][i], e->j[2][i], e->j[3][i], e->j[4][i], e->j[5][i], n[0],
                    n[1], n[2], e->hn[0][i], e->hn[1][i], e->hn[2][i]);
            eig_wrong++;
        }
    }
    free(flagged);
}

typedef struct {
    const CrestTile *t;
    CrestPt *pts;
    const int32_t *first, *cnt;
    int32_t *nsurf;
    HxCrestSurfel *out;
    int min_pts, GY, GX;
    float gap;
    double bz, by, bx;
} BinJob;

static int key_cmp(const void *a, const void *b) {
    const CrestPt *x = a, *y = b;
    return (x->key > y->key) - (x->key < y->key);
}

static void bin_cell(const BinJob *b, int lc, BinEntry *entries) {
    const CrestTile *t = b->t;
    int n = b->cnt[lc], made = 0;
    b->nsurf[lc] = 0;
    if (n < b->min_pts)
        return;
    CrestPt *p = b->pts + b->first[lc];
    qsort(p, (size_t)n, sizeof(*p), key_cmp);
    int cz = t->lz + lc / (t->ny * t->nx), cy = t->ly + (lc / t->nx) % t->ny,
        cx = t->lx + lc % t->nx;
    int64_t cell = ((int64_t)cz * b->GY + cy) * b->GX + cx;
    double mx = 0, my = 0, mz = 0;
    float rnx = p[0].nx, rny = p[0].ny, rnz = p[0].nz;
    for (int i = 0; i < n; i++) {
        double sgn = (p[i].nx * rnx + p[i].ny * rny + p[i].nz * rnz) < 0 ? -1.0 : 1.0;
        mx += sgn * p[i].nx;
        my += sgn * p[i].ny;
        mz += sgn * p[i].nz;
    }
    double ml = sqrt(mx * mx + my * my + mz * mz) + 1e-9;
    mx /= ml;
    my /= ml;
    mz /= ml;
    for (int i = 0; i < n; i++)
        entries[i] = (BinEntry){cell, i, (float)(p[i].x * mx + p[i].y * my + p[i].z * mz)};
    qsort(entries, (size_t)n, sizeof(*entries), bin_depth_cmp);
    HxCrestSurfel *dst = b->out + b->first[lc] / b->min_pts;
    for (int c0 = 0; c0 < n;) {
        int c1 = c0 + 1;
        while (c1 < n && entries[c1].depth - entries[c1 - 1].depth <= b->gap)
            c1++;
        if (c1 - c0 >= b->min_pts) {
            double sx = 0, sy = 0, sz = 0, snx = 0, sny = 0, snz = 0, ssc = 0, scw = 0, ssw = 0,
                   ssp = 0;
            double wtot = 0;
            for (int k = c0; k < c1; k++) {
                const CrestPt *q = &p[entries[k].idx];
                double w = q->score;
                double sgn = (q->nx * mx + q->ny * my + q->nz * mz) < 0 ? -1.0 : 1.0;
                sx += w * q->x;
                sy += w * q->y;
                sz += w * q->z;
                snx += w * sgn * q->nx;
                sny += w * sgn * q->ny;
                snz += w * sgn * q->nz;
                ssc += q->score;
                scw += w * 1.0f;
                ssw += w * 0.0f;
                ssp += w * 12.0f;
                wtot += w;
            }
            double nl = sqrt(snx * snx + sny * sny + snz * snz) + 1e-9;
            HxCrestSurfel r;
            r.x = b->bx + sx / wtot;
            r.y = b->by + sy / wtot;
            r.z = b->bz + sz / wtot;
            r.nx = snx / nl;
            r.ny = sny / nl;
            r.nz = snz / nl;
            r.score = (float)(ssc / (c1 - c0));
            r.cos_w = (float)(scw / wtot);
            r.sin_w = (float)(ssw / wtot);
            r.spacing = (float)(ssp / wtot);
            r.cell = (int32_t)cell;
            r.count = c1 - c0;
            dst[made++] = r;
        }
        c0 = c1;
    }
    b->nsurf[lc] = made;
}

static void bin_chunk(void *arg, size_t chunk) {
    const BinJob *b = arg;
    int ncell = b->t->nz * b->t->ny * b->t->nx;
    int lo = (int)chunk * 64, hi = lo + 64 < ncell ? lo + 64 : ncell;
    size_t cap = 0;
    BinEntry *entries = NULL;
    for (int lc = lo; lc < hi; lc++) {
        size_t n = (size_t)b->cnt[lc];
        if (n > cap) {
            free(entries);
            cap = n + n / 2;
            entries = malloc(cap * sizeof(*entries));
        }
        bin_cell(b, lc, entries);
    }
    free(entries);
}

static int grow_pts(size_t need) {
    if (need <= M.pts_cap)
        return 0;
    size_t want = need + need / 4;
    M.pts = buffer(want * sizeof(CrestPt));
    if (!M.pts) {
        M.pts_cap = 0;
        return -1;
    }
    M.pts_cap = want;
    return 0;
}

static void encode_mark(
    id<MTLComputeCommandEncoder> e, const CrestTile *t, size_t core, int ncell) {
    memset(M.cnt.contents, 0, (size_t)ncell * sizeof(int32_t));
    [e setBytes:t length:sizeof(*t) atIndex:0];
    [e setBuffer:M.full[3] offset:0 atIndex:1];
    [e setBuffer:M.cand offset:0 atIndex:2];
    [e setBuffer:M.nx offset:0 atIndex:3];
    [e setBuffer:M.ny offset:0 atIndex:4];
    [e setBuffer:M.nz offset:0 atIndex:5];
    [e setBuffer:M.mark offset:0 atIndex:6];
    [e setBuffer:M.cnt offset:0 atIndex:7];
    run(e, M.crest_mark, core);
}

static int crest_tile(
    const HxCrestTile *tile, const HxCrestSurfel **surfels, int64_t *count, int64_t *crest) {
    const HxCrestConfig *s = &M.s;
    CrestTile t;
    memset(&t, 0, sizeof(t));
    t.tZ = tile->pz1 - tile->pz0;
    t.tY = tile->py1 - tile->py0;
    t.tX = tile->px1 - tile->px0;
    if (!M.tile || !M.planes || tile->pz0 != M.slab_pz0 || t.tZ != M.slab_tZ || t.tY > M.tY ||
        t.tX > M.tX)
        return -1;
    double t0 = now();
    phase_from = t0;
    t.hZ = (t.tZ + 1) / 2;
    t.hY = (t.tY + 1) / 2;
    t.hX = (t.tX + 1) / 2;
    t.gZ = s->Z;
    t.gY = s->Y;
    t.gX = s->X;
    t.pz0 = tile->pz0;
    t.py0 = tile->py0;
    t.px0 = tile->px0;
    t.cz0 = tile->za - tile->pz0;
    t.cz1 = tile->zb - tile->pz0;
    t.cy0 = tile->ya - tile->py0;
    t.cy1 = tile->yb - tile->py0;
    t.cx0 = tile->xa - tile->px0;
    t.cx1 = tile->xb - tile->px0;
    t.stride = s->stride;
    t.lz = tile->za / s->stride;
    t.ly = tile->ya / s->stride;
    t.lx = tile->xa / s->stride;
    t.nz = (tile->zb - 1) / s->stride - t.lz + 1;
    t.ny = (tile->yb - 1) / s->stride - t.ly + 1;
    t.nx = (tile->xb - 1) / s->stride - t.lx + 1;
    t.y0 = (int)(s->box[2] + tile->py0);
    t.x0 = (int)(s->box[4] + tile->px0);
    t.s_min = s->s_min;
    t.curv_min = s->curv_min;
    int ncell = t.nz * t.ny * t.nx;
    size_t vox = (size_t)t.tZ * t.tY * t.tX, hvox = (size_t)t.hZ * t.hY * t.hX;
    size_t core = (size_t)(t.cz1 - t.cz0) * (t.cy1 - t.cy0) * (t.cx1 - t.cx0);
    if (ncell > M.ncell || core > M.core_cap || s->box[2] + tile->py1 >= (1 << 24) ||
        s->box[4] + tile->px1 >= (1 << 24))
        return -1;
    const double *cxf = M.centres, *cyf = cxf + t.tZ, *cxh = cyf + t.tZ, *cyh = cxh + t.hZ;
    float *centre = M.centre.contents;
    for (int z = 0; z < t.tZ; z++) {
        centre[2 * z] = (float)cxf[z];
        centre[2 * z + 1] = (float)cyf[z];
    }
    if (t.py0 != M.band_y) {
        M.band_y = t.py0;
        int ny0 = tile->ya + s->tile_yx - s->tile_pad, ny1 = ny0 + s->tile_yx + 2 * s->tile_pad;
        ny0 = ny0 < 0 ? 0 : ny0;
        ny1 = ny1 > s->Y ? s->Y : ny1;
        uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
        for (int z = 0; z < t.tZ && ny1 > ny0; z++) {
            const uint8_t *row = M.planes + (size_t)z * s->Y * s->X + (size_t)ny0 * s->X;
            uintptr_t from = (uintptr_t)row & ~(page - 1);
            madvise(
                (void *)from, (uintptr_t)(row + (size_t)(ny1 - ny0) * s->X) - from, MADV_WILLNEED);
        }
    }
    uint8_t *dst = M.tile.contents;
    size_t gpl = (size_t)s->Y * s->X;
    const uint8_t *planes = M.planes;
    int tY = t.tY, tX = t.tX, X = s->X, py0 = t.py0, px0 = t.px0;
    dispatch_apply(
        (size_t)t.tZ, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t z) {
          for (int y = 0; y < tY; y++)
              memcpy(dst + (z * tY + y) * tX, planes + z * gpl + (size_t)(py0 + y) * X + px0,
                  (size_t)tX);
        });
    phase_mark(0);
    memset(M.need.contents, 0, hvox);
    uint32_t *counters = M.counters.contents;
    counters[0] = counters[1] = counters[2] = 0;
    float *hc = M.hcentre.contents;
    for (int z = 0; z < t.hZ; z++) {
        float x = (float)cxh[z], y = (float)cyh[z];
        hc[4 * z] = x;
        hc[4 * z + 1] = (float)(cxh[z] - (double)x);
        hc[4 * z + 2] = y;
        hc[4 * z + 3] = (float)(cyh[z] - (double)y);
    }
    id<MTLBuffer> __strong *F = M.full;
    id<MTLBuffer> __strong *H = M.half;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [M.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        uint32_t n = (uint32_t)vox;
        [e setBuffer:M.tile offset:0 atIndex:0];
        [e setBuffer:F[0] offset:0 atIndex:1];
        [e setBytes:&n length:sizeof(n) atIndex:2];
        run(e, M.fused, vox);
        blur(e, F[0], F[1], F[3], F[2], t.tZ, t.tY, t.tX, 0, s->r_sm);
        [e setBuffer:F[2] offset:0 atIndex:0];
        [e setBytes:&t length:sizeof(t) atIndex:1];
        for (int k = 0; k < 7; k++)
            [e setBuffer:H[k] offset:0 atIndex:2 + k];
        run(e, M.half_accum, hvox);
        blur(e, H[0], H[7], H[8], H[0], t.hZ, t.hY, t.hX, 1, s->r_hs);
        for (int k = 1; k < 7; k++)
            blur(e, H[k], H[7], H[8], H[k], t.hZ, t.hY, t.hX, 2, s->r_hj);
        [e setBytes:&t length:sizeof(t) atIndex:0];
        [e setBuffer:F[2] offset:0 atIndex:1];
        [e setBuffer:H[0] offset:0 atIndex:2];
        [e setBuffer:F[3] offset:0 atIndex:3];
        run(e, M.score, vox);
        [e setBytes:&t length:sizeof(t) atIndex:0];
        [e setBuffer:F[3] offset:0 atIndex:1];
        [e setBuffer:M.need offset:0 atIndex:2];
        [e setBuffer:M.cand offset:0 atIndex:3];
        run(e, M.prepare, core);
        uint32_t hn = (uint32_t)hvox;
        [e setBuffer:M.need offset:0 atIndex:0];
        [e setBuffer:M.list offset:0 atIndex:1];
        [e setBuffer:M.counters offset:0 atIndex:2];
        [e setBytes:&hn length:sizeof(hn) atIndex:3];
        run(e, M.gather_need, hvox);
        [e setBuffer:M.list offset:0 atIndex:0];
        [e setBuffer:M.counters offset:0 atIndex:1];
        for (int k = 0; k < 6; k++)
            [e setBuffer:H[1 + k] offset:0 atIndex:2 + k];
        for (int k = 0; k < 3; k++)
            [e setBuffer:H[9 + k] offset:0 atIndex:8 + k];
        [e setBuffer:M.hcentre offset:0 atIndex:11];
        [e setBytes:&t length:sizeof(t) atIndex:12];
        [e setBuffer:M.eflags offset:0 atIndex:13];
        [e setBuffer:M.counters offset:2 * sizeof(uint32_t) atIndex:14];
        run(e, M.eig, hvox);
        [e endEncoding];
        if (finish(cb))
            return -1;
    }
    phase_mark(1);
    EigJob ej = {.t = &t, .list = M.eflags.contents, .count = counters[2], .cxh = cxh, .cyh = cyh};
    for (int k = 0; k < 6; k++)
        ej.j[k] = H[1 + k].contents;
    for (int k = 0; k < 3; k++)
        ej.hn[k] = H[9 + k].contents;
    if (getenv("HX_EIG_CHECK"))
        eig_check(&ej, M.list.contents, counters[0]);
    dispatch_apply_f((ej.count + 4095) / 4096,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ej, eig_chunk);
    phase_mark(2);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [M.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setBytes:&t length:sizeof(t) atIndex:0];
        [e setBuffer:M.cand offset:0 atIndex:1];
        [e setBuffer:H[9] offset:0 atIndex:2];
        [e setBuffer:H[10] offset:0 atIndex:3];
        [e setBuffer:H[11] offset:0 atIndex:4];
        [e setBuffer:M.centre offset:0 atIndex:5];
        [e setBuffer:M.nx offset:0 atIndex:6];
        [e setBuffer:M.ny offset:0 atIndex:7];
        [e setBuffer:M.nz offset:0 atIndex:8];
        [e setBuffer:M.flags offset:0 atIndex:9];
        [e setBuffer:M.counters offset:sizeof(uint32_t) atIndex:10];
        run(e, M.core_normal, core);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encode_mark(e, &t, core, ncell);
        [e endEncoding];
        if (finish(cb))
            return -1;
    }
    phase_mark(3);
    uint32_t nflag = counters[1];
    if (nflag) {
        const uint32_t *flags = M.flags.contents;
        float *nx = M.nx.contents, *ny = M.ny.contents, *nz = M.nz.contents;
        uint32_t cy_n = (uint32_t)(t.cy1 - t.cy0), cx_n = (uint32_t)(t.cx1 - t.cx0);
        for (uint32_t f = 0; f < nflag; f++) {
            uint32_t i = flags[f];
            int z = t.cz0 + (int)(i / (cy_n * cx_n));
            int y = t.cy0 + (int)((i / cx_n) % cy_n);
            int x = t.cx0 + (int)(i % cx_n);
            double ry = (double)((int64_t)t.y0 + y) - cyf[z];
            double rx = (double)((int64_t)t.x0 + x) - cxf[z];
            if (nx[i] * rx + ny[i] * ry < 0.0) {
                nx[i] = -nx[i];
                ny[i] = -ny[i];
                nz[i] = -nz[i];
            }
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [M.queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            encode_mark(e, &t, core, ncell);
            [e endEncoding];
            if (finish(cb))
                return -1;
        }
    }
    phase_mark(4);
    double t1 = now();
    M.stats.kernels += t1 - t0;
    const int32_t *cnt = M.cnt.contents;
    int32_t *first = M.first.contents;
    int64_t points = 0;
    for (int c = 0; c < ncell; c++) {
        first[c] = (int32_t)points;
        points += cnt[c];
    }
    *surfels = NULL;
    *count = 0;
    *crest = points;
    M.stats.tiles++;
    if (!points)
        return 0;
    if (points >= (int64_t)1 << 31 || grow_pts((size_t)points))
        return -1;
    memset(M.fill.contents, 0, (size_t)ncell * sizeof(int32_t));
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [M.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setBytes:&t length:sizeof(t) atIndex:0];
        [e setBuffer:F[3] offset:0 atIndex:1];
        [e setBuffer:M.nx offset:0 atIndex:2];
        [e setBuffer:M.ny offset:0 atIndex:3];
        [e setBuffer:M.nz offset:0 atIndex:4];
        [e setBuffer:M.mark offset:0 atIndex:5];
        [e setBuffer:M.first offset:0 atIndex:6];
        [e setBuffer:M.fill offset:0 atIndex:7];
        [e setBuffer:M.pts offset:0 atIndex:8];
        run(e, M.crest_fill, core);
        [e endEncoding];
        if (finish(cb))
            return -1;
    }
    phase_mark(5);
    size_t slots = (size_t)points / (size_t)s->min_cell_pts + 1;
    if (slots > M.stmp_cap) {
        free(M.stmp);
        M.stmp_cap = slots + slots / 4;
        M.stmp = malloc(M.stmp_cap * sizeof(HxCrestSurfel));
        if (!M.stmp) {
            M.stmp_cap = 0;
            return -1;
        }
    }
    BinJob bj = {.t = &t,
        .pts = M.pts.contents,
        .first = first,
        .cnt = cnt,
        .nsurf = M.nsurf,
        .out = M.stmp,
        .min_pts = s->min_cell_pts,
        .GY = s->GY,
        .GX = s->GX,
        .gap = s->min_layer_gap,
        .bz = (double)s->box[0],
        .by = (double)s->box[2],
        .bx = (double)s->box[4]};
    dispatch_apply_f((size_t)(ncell + 63) / 64,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &bj, bin_chunk);
    int64_t made = 0;
    for (int c = 0; c < ncell; c++)
        made += M.nsurf[c];
    if ((size_t)made > M.host_cap) {
        size_t want = (size_t)made + (size_t)made / 4;
        HxCrestSurfel *grown = realloc(M.host_out, want * sizeof(HxCrestSurfel));
        if (!grown)
            return -1;
        M.host_out = grown;
        M.host_cap = want;
    }
    int64_t at = 0;
    for (int c = 0; c < ncell; c++) {
        memcpy(M.host_out + at, M.stmp + first[c] / s->min_cell_pts,
            (size_t)M.nsurf[c] * sizeof(HxCrestSurfel));
        at += M.nsurf[c];
    }
    phase_mark(6);
    *surfels = M.host_out;
    *count = made;
    M.stats.binning += now() - t1;
    return 0;
}

static void crest_end(HxCrestStats *stats) {
    if (getenv("HX_EIG_CHECK"))
        fprintf(stderr, "crest: %lld unflagged GPU eigen results differ from the CPU\n",
            (long long)eig_wrong);
    if (getenv("HX_CREST_TRACE"))
        fprintf(stderr,
            "crest: copy %.2f gpu %.2f eig %.2f normal %.2f flags %.2f fill %.2f bin %.2f\n",
            phase[0], phase[1], phase[2], phase[3], phase[4], phase[5], phase[6]);
    crest_free();
    if (stats)
        *stats = M.stats;
}

const HxCrestBackend *hx_crest_backend(void) {
    static const HxCrestBackend api = {.open = crest_open,
        .begin = crest_begin,
        .slab = crest_slab,
        .tile = crest_tile,
        .end = crest_end};
    return &api;
}
