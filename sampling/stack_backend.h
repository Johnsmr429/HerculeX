#ifndef HX_STACK_BACKEND_H
#define HX_STACK_BACKEND_H
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int64_t brick[3], grid[3];
    const uint8_t *bytes;
    const int64_t *offsets;
    int64_t mapped;
} HxStackStore;

typedef struct {
    const float *planes;
    int rows, cols, stride, layers;
    uint8_t *output;
} HxStackGrid;

typedef struct {
    void *(*open)(const HxStackStore *, size_t);
    int (*sample)(void *, const HxStackGrid *);
    void (*close)(void *);
} HxStackBackend;

const HxStackBackend *hx_texture_backend(void);

#ifdef __cplusplus
}
#endif
#endif
