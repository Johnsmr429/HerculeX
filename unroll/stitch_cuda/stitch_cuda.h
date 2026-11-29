#ifndef STITCH_CUDA_H
#define STITCH_CUDA_H
#include "stitch_backend.h"
typedef HxStitchDevice StitchCuda;
#ifdef __cplusplus
extern "C" {
#endif
StitchCuda *stitch_cuda_open(void);
void stitch_cuda_close(StitchCuda *g);
const char *stitch_cuda_name(const StitchCuda *g);
void stitch_cuda_timed(StitchCuda *g);
void stitch_cuda_report(const StitchCuda *g);
int stitch_cuda_unit(
    StitchCuda *g, int32_t unit, const StitchSurfel *surfels, const int32_t *piece, int64_t count);
void stitch_cuda_units_drop(StitchCuda *g);
int64_t stitch_cuda_seam(StitchCuda *g, int32_t unit_a, int32_t unit_b, double lo, double hi,
    float reach, float normal_reach, StitchSeamHit **hits);
int64_t stitch_cuda_rays(
    StitchCuda *g, int32_t unit, int32_t every, double reach, StitchRayHit **hits);
int stitch_cuda_emit_open(StitchCuda *g, int64_t nodes, int32_t sheets, const int64_t *sheet_first,
    const StitchSurfel *const *sheet_nodes, const int32_t *order, int32_t stride, int32_t curl,
    int32_t bridge, double phi_gate, int32_t *label, int32_t **pairs, int64_t *pair_count);
int stitch_cuda_emit_bridges(StitchCuda *g, const int32_t *from, const int32_t *to, int64_t count);
int stitch_cuda_emit_flatten(StitchCuda *g, const int32_t *slot_node, int64_t slots,
    const int64_t *piece_first, int32_t pieces, int32_t steps, double tolerance, double held,
    float *u, float *v);
int stitch_cuda_emit_rows(
    StitchCuda *g, const int32_t *nodes, int64_t count, int64_t *first, int32_t **to);
void stitch_cuda_emit_close(StitchCuda *g);

#ifdef __cplusplus
}
#endif

#endif
