#include "../unroll/trace_tiles.c"
#include "../unroll/ray_math.h"
static int expected;
static int pass(const HxEdgeTile *t, const HxSurfaceView *v, const Surfel *s, const int32_t *first,
    const int32_t *base, int n, SEdge **edges, int64_t *m) {
    if (n != expected || first[0] || first[3] != n || s[n - 1].cell != n - 1)
        return -1;
    if (n > 1) {
        *edges = calloc(1, sizeof(SEdge));
        **edges = (SEdge){base[n - 2], base[n - 1], 1, 0, 0};
        *m = 1;
    }
    return 0;
}
int main(void) {
    int start[3] = {0}, count[3] = {0};
    HxTileGraph graph = {.base = start, .count = count, .grid = {1, 1, 3}};
    HxEdgeTile tile = {.shape = {1, 1, 3}};
    Surfel s[3] = {{.cell = 0}, {.cell = 1}, {.cell = 2}};
    for (int i = 0; i < 3; i++) {
        expected = i + 1;
        tile.previous = i;
        if (hx_trace_tile_edges(&graph, &tile, NULL, s, i, i + 1, pass))
            return 1;
    }
    if (graph.length != 2 || graph.edges[1].a != 1 || graph.edges[1].b != 2)
        return 1;
    free(graph.edges);
    int cells[] = {0, 1, 2, 3}, neighbors[] = {0};
    int64_t off[] = {0, 0, 0, 0};
    HxRayGrid g = {.surfels = s,
        .cell_first = cells,
        .adj_to = neighbors,
        .adj_eid = neighbors,
        .adj_off = off,
        .stride = 8,
        .GX = 3,
        .GY = 1,
        .GZ = 1,
        .X = 24,
        .Y = 8,
        .Z = 8};
    for (int i = 0; i < 3; i++)
        s[i] = (Surfel){.x = 4 + 8 * i, .y = 4, .z = 4, .nx = 1, .patch = i, .score = 1, .cell = i};
    RayObs ray;
    PairI32 pairs[84];
    int n = 0;
    if (!hx_normal_at(&g, 0, &ray, pairs, &n) || ray.lower != 0 || ray.upper != 1 ||
        ray.dist != 8 || n != 4 || pairs[2].b != 2)
        return 1;
    SEdge gaps[4];
    if (hx_gap_at(&g, 0, 32, gaps))
        return 1;
    return 0;
}
