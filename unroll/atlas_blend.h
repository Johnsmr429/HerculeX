#ifndef HX_ATLAS_BLEND_H
#define HX_ATLAS_BLEND_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const void *weighted;
    int64_t plane, row;
    int32_t first[3], extent[3], weight_first[3];
} HxAtlasTile;

typedef struct {
    const void *weights, *mask;
    void *output;
    int32_t origin[3], shape[3], mask_shape[3], tile;
} HxAtlasBlend;

int hx_atlas_blend(const HxAtlasBlend *, const HxAtlasTile *, int32_t count, void *queue);

#ifdef __cplusplus
}
#endif
#endif
