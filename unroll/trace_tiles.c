#include "trace_backend.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>

int hx_trace_tile_edges(HxTileGraph *g, const HxEdgeTile *tile, const HxSurfaceView *view,
    const Surfel *s, int32_t begin, int32_t end, HxEdgePass pass) {
    if (begin == end)
        return 0;
    for (int i = begin; i < end;) {
        int start = i, cell = s[i].cell;
        while (i < end && s[i].cell == cell)
            i++;
        if (cell < 0 || cell >= (int64_t)g->grid[0] * g->grid[1] * g->grid[2] || g->count[cell])
            return -1;
        g->base[cell] = start;
        g->count[cell] = i - start;
    }
    int64_t cells = (int64_t)tile->shape[0] * tile->shape[1] * tile->shape[2];
    if (cells <= 0 || cells >= INT_MAX)
        return -1;
    int *first = malloc((size_t)(cells + 1) * sizeof(int)),
        *base = malloc((size_t)cells * sizeof(int));
    if (!first || !base) {
        free(first);
        free(base);
        return -1;
    }
    int n = 0, index = 0;
    for (int z = 0; z < tile->shape[0]; z++)
        for (int y = 0; y < tile->shape[1]; y++)
            for (int x = 0; x < tile->shape[2]; x++) {
                int key = (((z + tile->first[0]) * g->grid[1] + y + tile->first[1]) * g->grid[2] +
                    x + tile->first[2]);
                int count = g->count[key];
                base[index] = count ? g->base[key] : 0;
                first[index++] = n;
                n += count;
            }
    first[cells] = n;
    Surfel *local = malloc((size_t)n * sizeof(*local));
    if (!local) {
        free(first);
        free(base);
        return -1;
    }
    for (int i = 0; i < cells; i++)
        for (int j = first[i]; j < first[i + 1]; j++) {
            local[j] = s[base[i] + j - first[i]];
            local[j].cell = i;
        }
    SEdge *edges = NULL;
    int64_t added = 0;
    int failed = pass(tile, view, local, first, base, n, &edges, &added);
    free(local);
    free(first);
    free(base);
    if (!failed && added > 0) {
        if (added > INT_MAX - g->length)
            failed = 1;
        else if (g->length + added > g->capacity) {
            int64_t cap = g->length + added + g->length / 3;
            SEdge *grown = realloc(g->edges, (size_t)cap * sizeof(SEdge));
            if (!grown)
                failed = 1;
            else {
                g->edges = grown;
                g->capacity = cap;
            }
        }
        if (!failed) {
            memcpy(g->edges + g->length, edges, (size_t)added * sizeof(SEdge));
            g->length += added;
        }
    }
    free(edges);
    return failed ? -1 : 0;
}
