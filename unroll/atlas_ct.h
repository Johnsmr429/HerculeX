#ifndef HX_ATLAS_CT_H
#define HX_ATLAS_CT_H
#include <stdint.h>
void *hx_ct_open(const char *url, int workers);
int hx_ct_info(void *, int64_t shape[3], int32_t chunk[3], uint8_t *fill);
int hx_ct_read(void *, const int32_t *zyx, int n, uint8_t *bytes);
int hx_ct_region(const int32_t chunk[3], const int32_t start[3], const int32_t extent[3],
    const int32_t shape[3], const uint8_t *const *bricks, uint8_t *out);
void hx_ct_close(void *);
#endif
