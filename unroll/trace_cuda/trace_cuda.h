#ifndef TRACE_CUDA_H
#define TRACE_CUDA_H
#include "crest_backend.h"
typedef HxCrestConfig TraceCudaCrest;
typedef HxCrestTile TraceCudaTile;
typedef HxCrestSurfel TraceCudaSurfel;
typedef HxCrestStats TraceCudaStats;
#ifdef __cplusplus
extern "C" {
#endif
int trace_cuda_open(void);
int trace_cuda_crest_begin(const TraceCudaCrest *setup, int borrowed);
int trace_cuda_crest_view(const TraceCudaTile *, HxSurfaceView, const double *);
HxSurfaceView trace_cuda_tile_view(const TraceCudaTile *);
int trace_cuda_crest_slab(const uint8_t *planes, int pz0, int tZ, const double *centres);
int trace_cuda_crest_tile(
    const TraceCudaTile *tile, const TraceCudaSurfel **surfels, int64_t *count, int64_t *crest);
void trace_cuda_crest_end(TraceCudaStats *stats);

#ifdef __cplusplus
}
#endif

#endif
