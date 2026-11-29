#ifndef HX_RAY_BACKEND_H
#define HX_RAY_BACKEND_H
#include "trace_backend.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    int32_t a, b;
} PairI32;
typedef struct {
    int32_t lower, upper;
    float dist, dw_phase;
    int32_t count;
} RayObs;
typedef struct {
    int32_t ca, cb, u, v;
    float dist, align;
} StitchLink;

typedef struct {
    const Surfel *surfels;
    const SEdge *edges;
    const int64_t *adj_off;
    const int32_t *adj_eid, *adj_to, *cell_first;
    const uint8_t *bu8;
    const int8_t *ni8, *pi8;
    int64_t nsurf, nedges, box[6];
    int X, Y, Z, GX, GY, GZ, stride, curl;
    size_t vox;
} HxRayGrid;
typedef struct {
    const int32_t *patch_root, *patch_wc, *root_sz;
    int patches, cur_min_root;
    double cur_reach;
    float cur_min_ca, cur_max_dn_arc, cur_max_dn_uv;
} HxStitchSweep;
typedef struct {
    void *(*open)(const HxRayGrid *);
    int (*patch)(void *, float, Surfel *, SEdge *, int32_t *, int64_t *);
    int (*geometry)(
        void *, double, SEdge **, int64_t *, RayObs **, int64_t *, PairI32 **, int64_t *);
    int (*stitch)(void *, const HxStitchSweep *, const int32_t *, StitchLink **, int64_t *);
    void (*close)(void *);
} HxRayBackend;
int hx_ray_host_patches(const HxRayGrid *, float, Surfel *, SEdge *, int32_t *, int64_t *);
const HxRayBackend *hx_ray_backend(void);
#ifdef __cplusplus
}
#endif
#endif
