#ifndef HX_TRACE_MUTEX_H
#define HX_TRACE_MUTEX_H
#include <math.h>
#include <stdint.h>

typedef struct {
    int32_t head, tail, patches, surfels;
    uint64_t members, targets;
} HxPatchGroup;

typedef struct {
    HxPatchGroup *group;
    int32_t *next, *parent;
    const int32_t *sizes;
    int64_t *offset;
    int32_t *to;
} HxPatchMerges;

static inline int32_t hx_patch_find(int32_t *parent, int32_t p) {
    while (parent[p] != p)
        p = parent[p] = parent[parent[p]];
    return p;
}

static inline uint64_t hx_patch_bit(int32_t p) {
    return UINT64_C(1) << (((uint32_t)p * UINT32_C(2654435761)) >> 26);
}

static inline void hx_patch_index(
    HxPatchMerges *m, int32_t n, const int32_t *winding, const float *theta, int curl) {
    int64_t kept = 0;
    for (int32_t p = 0; p < n; p++) {
        int64_t begin = m->offset[p], end = m->offset[p + 1];
        m->offset[p] = kept;
        uint64_t targets = 0;
        for (int64_t i = begin; i < end; i++) {
            int32_t q = m->to[i];
            int turn = -(int)lrint(((double)theta[q] - theta[p]) / (2.0 * M_PI));
            if ((int64_t)winding[q] - winding[p] == curl * turn) {
                m->to[kept++] = q;
                targets |= hx_patch_bit(q);
            }
        }
        int head = targets ? p : -1;
        m->group[p] = (HxPatchGroup){head, head, 1, m->sizes[p], hx_patch_bit(p), targets};
        m->next[p] = -1;
        m->parent[p] = p;
    }
    m->offset[n] = kept;
}

static inline int hx_patch_merge(HxPatchMerges *m, int32_t ra, int32_t rb) {
    if (m->group[ra].patches < m->group[rb].patches) {
        int32_t swap = ra;
        ra = rb;
        rb = swap;
    }
    HxPatchGroup *a = m->group + ra, *b = m->group + rb;
    if (b->targets & a->members) {
        int min_s = a->surfels < b->surfels ? a->surfels : b->surfels;
        int max_p = min_s >= 250 ? 4 : min_s >= 80 ? 2 : 1;
        int max_s = (int)(.015 * (double)min_s), patches = 0, surfels = 0;
        for (int p = b->head; p >= 0; p = m->next[p])
            for (int64_t i = m->offset[p]; i < m->offset[p + 1]; i++)
                if (hx_patch_find(m->parent, m->to[i]) == ra) {
                    surfels += m->sizes[p];
                    if (++patches >= max_p && surfels > max_s)
                        return 0;
                    break;
                }
    }
    m->parent[rb] = ra;
    if (b->head >= 0) {
        if (a->tail >= 0)
            m->next[a->tail] = b->head;
        else
            a->head = b->head;
        a->tail = b->tail;
    }
    a->patches += b->patches;
    a->surfels += b->surfels;
    a->members |= b->members;
    a->targets |= b->targets;
    return 1;
}

#endif
