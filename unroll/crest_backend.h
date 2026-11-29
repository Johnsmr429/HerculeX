#ifndef HX_CREST_BACKEND_H
#define HX_CREST_BACKEND_H

#include <stdint.h>
#include "trace_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int Z, Y, X, GY, GX;
    int stride, tile_z, tile_yx, tile_pad, min_cell_pts;
    int64_t box[6];
    float s_min, curv_min, min_layer_gap;
    int r_sm, r_hs, r_hj;
    float k_sm[65], k_hs[65], k_hj[65];
} HxCrestConfig;

typedef struct {
    int za, zb, ya, yb, xa, xb;
    int pz0, pz1, py0, py1, px0, px1;
} HxCrestTile;

typedef struct {
    double x, y, z, nx, ny, nz;
    float score, cos_w, sin_w, spacing;
    int32_t cell, count;
} HxCrestSurfel;

typedef struct {
    double upload, kernels, binning;
    int64_t slabs, tiles, bytes;
} HxCrestStats;

typedef struct {
    int (*open)(void);
    int (*begin)(const HxCrestConfig *setup, int borrowed);
    int (*view)(const HxCrestTile *, HxSurfaceView, const double *);
    HxSurfaceView (*tile_view)(const HxCrestTile *);
    int (*slab)(const uint8_t *planes, int pz0, int tZ, const double *centres);
    int (*tile)(
        const HxCrestTile *tile, const HxCrestSurfel **surfels, int64_t *count, int64_t *crest);
    void (*end)(HxCrestStats *stats);
} HxCrestBackend;
const HxCrestBackend *hx_crest_backend(void);

#ifdef __cplusplus
}
#endif

#endif
