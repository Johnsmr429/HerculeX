#ifndef HX_LEVEL_DEVICE_H
#define HX_LEVEL_DEVICE_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t head, sister;
} HxLevelArc;

typedef struct {
    int32_t vertices, terms;
    const int32_t *first, *forward, *bias;
    const HxLevelArc *arcs;
    const int32_t *p, *q, *k;
} HxLevelTopology;

typedef struct {
    void *(*open)(const HxLevelTopology *);
    int64_t (*solve)(void *, const int32_t *, const int32_t *, int32_t *, int32_t, int64_t *);
    int (*draws)(void *, int32_t, uint64_t, int32_t *);
    void (*close)(void *);
} HxLevelBackend;

void *hx_level_prepare(const HxLevelBackend *backend, int64_t vertices, int64_t terms,
    const int32_t *p, const int32_t *q, const int32_t *k);
const HxLevelBackend *hx_flow_backend(void);

#ifdef __cplusplus
}
#endif
#endif
