#include "../unroll/trace_mutex.h"
#include <stdio.h>
#include <string.h>

enum { N = 143, DEGREE = 11 };

static uint32_t rng = 192;
static uint32_t pick(uint32_t limit) {
    rng = rng * UINT32_C(1664525) + UINT32_C(1013904223);
    return (rng >> 8) % limit;
}

static int reference(int *root, int a, int b, const int *to, int degree, const int *size,
    const int *winding, const float *theta, int curl) {
    int nodes_a = 0, nodes_b = 0, size_a = 0, size_b = 0;
    for (int p = 0; p < N; p++) {
        if (root[p] == a) {
            nodes_a++;
            size_a += size[p];
        }
        if (root[p] == b) {
            nodes_b++;
            size_b += size[p];
        }
    }
    if (nodes_a < nodes_b) {
        int tmp = a;
        a = b;
        b = tmp;
    }
    int s = size_a < size_b ? size_a : size_b, hits = 0, area = 0;
    for (int p = 0; p < N; p++) {
        if (root[p] != b)
            continue;
        for (int j = 0; j < degree; j++) {
            int q = to[degree * p + j];
            int delta = -(int)lrint(((double)theta[q] - theta[p]) / (2 * M_PI));
            if (root[q] == a && winding[q] - winding[p] == curl * delta) {
                hits++;
                area += size[p];
                break;
            }
        }
    }
    if (hits >= (s >= 250 ? 4 : s >= 80 ? 2 : 1) && area > (int)(0.015 * s))
        return 0;
    for (int p = 0; p < N; p++)
        if (root[p] == b)
            root[p] = a;
    return 1;
}

int main(void) {
    int accepted = 0, rejected = 0;
    for (int mode = 0; mode < 6; mode++) {
        HxPatchGroup groups[N];
        int parent[N], root[N], next[N], sizes[N], winding[N], raw[N * DEGREE],
            filtered[N * DEGREE];
        int64_t off[N + 1];
        float theta[N];
        int degree = mode < 2 ? 0 : mode < 4 ? 1 : DEGREE, curl = mode % 2 ? -1 : 1;
        for (int p = 0; p < N; p++) {
            root[p] = p;
            sizes[p] = 1 + pick(32);
            winding[p] = (int)pick(3) - 1;
            theta[p] = ((int)pick(400) - 200) / 50.f;
            off[p] = degree * p;
            for (int j = 0; j < degree; j++)
                raw[degree * p + j] = pick(N);
        }
        off[N] = N * degree;
        memcpy(filtered, raw, (size_t)(N * degree) * sizeof(int));
        HxPatchMerges index = {groups, next, parent, sizes, off, filtered};
        hx_patch_index(&index, N, winding, theta, curl);
        for (int t = 0; t < 4 * N; t++) {
            int p = pick(N), q = pick(N), a = root[p], b = root[q];
            if (a == b)
                continue;
            int wanted = reference(root, a, b, raw, degree, sizes, winding, theta, curl);
            if (hx_patch_merge(&index, a, b) != wanted)
                return 1;
            for (int i = 0; i < N; i++)
                if (hx_patch_find(parent, i) != root[i])
                    return 1;
            accepted += wanted;
            rejected += !wanted;
        }
    }
    printf("mutex decisions matched for %d merges and %d conflicts\n", accepted, rejected);
    return !accepted || !rejected;
}
