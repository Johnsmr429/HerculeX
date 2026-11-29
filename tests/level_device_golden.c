#include "../unroll/winding/level_solver.c"
#include <stdio.h>

static int checked, ordered;

static void *inspect(const HxLevelTopology *g) {
    if (!!g->bias != ordered || g->first[0] || g->first[g->vertices] != 2 * g->terms)
        return NULL;
    for (int t = 0; t < g->terms; t++) {
        int p = g->p[t], q = g->q[t], a = g->bias ? t + g->bias[p] : g->forward[t];
        int b = g->arcs[a].sister;
        if (a < g->first[p] || a >= g->first[p + 1] || b < g->first[q] || b >= g->first[q + 1] ||
            g->arcs[a].head != q || g->arcs[b].head != p || g->arcs[b].sister != a)
            return NULL;
    }
    return &checked;
}

static int warm_equivalence(void) {
    const int n = 65536, terms = 2 * n;
    int32_t *data = calloc((size_t)5 * terms + 2 * n, sizeof(int32_t));
    if (!data)
        return 0;
    int32_t *p = data, *q = p + terms, *k = q + terms, *up = k + terms, *dn = up + terms;
    int32_t *warm = dn + terms, *cold = warm + n;
    for (int t = 0; t < terms; t++) {
        int v = t / 2, base = v & ~15;
        p[t] = v;
        q[t] = base + ((v + (t % 2 ? 3 : 1)) & 15);
        k[t] = (v + 3 * t) % 19 - 9;
        up[t] = 2 + v % 5;
        dn[t] = 1 + t % 7;
    }
    int64_t a[3], b[3];
    unsetenv("HX_NO_WARM");
    int64_t first = hx_level_minimize(n, terms, p, q, k, up, dn, warm, 8, a);
    setenv("HX_NO_WARM", "1", 1);
    int64_t second = hx_level_minimize(n, terms, p, q, k, up, dn, cold, 8, b);
    int ok = first >= 0 && second >= 0 && a[2] == b[2] && !memcmp(warm, cold, n * sizeof(*warm));
    free(data);
    return ok;
}

int main(void) {
    int p[] = {0, 0, 1, 2}, q[] = {1, 3, 2, 3}, k[] = {3, 0, 0, 1};
    HxLevelBackend backend = {.open = inspect};
    ordered = 1;
    if (hx_level_prepare(&backend, 4, 4, p, q, k) != &checked)
        return 1;
    p[2] = 2;
    q[2] = 1;
    ordered = 0;
    if (hx_level_prepare(&backend, 4, 4, p, q, k) != &checked ||
        hx_level_prepare(NULL, 4, 4, p, q, k) || hx_level_prepare(&backend, 4, 0, p, q, k))
        return 1;
    return warm_equivalence() ? 0 : 1;
}
