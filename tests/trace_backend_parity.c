#include "../unroll/winding/level_device.h"
#include "../sampling/stack_backend.h"
#include "../unroll/ray_math.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int64_t hx_level_minimize(int64_t, int64_t, const int32_t *, const int32_t *, const int32_t *,
    const int32_t *, const int32_t *, int32_t *, int32_t, int64_t *);

static uint64_t random_word(uint64_t *seed) {
    uint64_t z = (*seed += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static int check_flow(void) {
    const HxLevelBackend *api = hx_flow_backend();
    enum { N = 19, M = 71 };
    int p[M], q[M], k[M], up[M], dn[M], d_up[M], d_dn[M], x[N], y[N], initial[N], want[M], got[M];
    uint64_t rng = 17, draw_seed = UINT64_C(0x5eed1545cafe0001);
    for (int run = 0; run < 8; run++) {
        for (int t = 0; t < M; t++) {
            p[t] = random_word(&rng) % N;
            q[t] = (p[t] + 1 + random_word(&rng) % (N - 1)) % N;
            k[t] = (int)(random_word(&rng) % 11) - 5;
            up[t] = 1 + random_word(&rng) % 32;
            dn[t] = 1 + random_word(&rng) % 32;
        }
        for (int i = 0; i < N; i++)
            x[i] = y[i] = (int)(random_word(&rng) % 15) - 7;
        void *device = hx_level_prepare(api, N, M, p, q, k);
        int64_t a[3], b[3];
        if (!device || hx_level_minimize(N, M, p, q, k, up, dn, x, 32, a) < 0 ||
            api->solve(device, up, dn, y, 32, b) < 0 || a[2] != b[2])
            return 1;
        memcpy(initial, y, sizeof(y));
        memset(want, 0, sizeof(want));
        if (api->draws(device, 8, draw_seed, got))
            return 1;
        uint64_t seed = draw_seed;
        for (int d = 0; d < 8; d++) {
            for (int t = 0; t < M; t++) {
                double u = ((random_word(&seed) >> 11) + .5) / 9007199254740992.;
                double m = .25 - .75 * log(u);
                d_up[t] = (int)fmax(1, lrint(up[t] * m));
                d_dn[t] = (int)fmax(1, lrint(dn[t] * m));
            }
            memcpy(x, initial, sizeof(x));
            if (hx_level_minimize(N, M, p, q, k, d_up, d_dn, x, 8, a) < 0)
                return 1;
            for (int t = 0; t < M; t++)
                want[t] += x[q[t]] - x[p[t]] == k[t];
        }
        if (memcmp(want, got, sizeof(want)))
            return 1;
        api->close(device);
    }
    return 0;
}

static int check_parallel_draws(void) {
    enum { pairs = 131072, n = 2 * pairs };
    int *data = calloc((size_t)8 * n, sizeof(*data));
    if (!data)
        return 1;
    int *p = data, *q = p + n, *k = q + n, *w = k + n, *x = w + n, *votes = x + n,
        *wins = votes + n, *ties = wins + n;
    for (int t = 0; t < n; t++) {
        p[t] = t & ~1;
        q[t] = p[t] + 1;
        k[t] = t & 1;
        w[t] = k[t] ? 11 : 13;
    }
    const HxLevelBackend *api = hx_flow_backend();
    void *device = hx_level_prepare(api, n, n, p, q, k);
    int64_t stats[3];
    uint64_t seed = UINT64_C(0x5eed1545cafe0001);
    int ok = device && api->solve(device, w, w, x, 1, stats) >= 0 && stats[2] == 11 * pairs &&
        !api->draws(device, 8, seed, votes);
    for (int d = 0; ok && d < 8; d++)
        for (int i = 0; i < n; i += 2) {
            int weight[2];
            for (int j = 0; j < 2; j++) {
                double u = ((random_word(&seed) >> 11) + .5) / 9007199254740992.;
                weight[j] = (int)fmax(1, lrint(w[i + j] * (.25 - .75 * log(u))));
            }
            wins[i] += weight[0] > weight[1];
            ties[i] += weight[0] == weight[1];
        }
    for (int i = 0; ok && i < n; i += 2)
        ok = votes[i] + votes[i + 1] == 8 && votes[i] >= wins[i] && votes[i] <= wins[i] + ties[i];
    if (device)
        api->close(device);
    free(data);
    return !ok;
}

static double sample(const uint8_t *data, const int64_t *offset, double x, double y, double z) {
    int ix = floor(x), iy = floor(y), iz = floor(z);
    double r = 0;
    for (int dz = 0; dz < 2; dz++)
        for (int dy = 0; dy < 2; dy++)
            for (int dx = 0; dx < 2; dx++) {
                int a = ix + dx, b = iy + dy, c = iz + dz;
                if (a < 0 || b < 0 || c < 0 || a >= 8 || b >= 8 || c >= 8)
                    continue;
                int key = (c / 4 * 2 + b / 4) * 2 + a / 4;
                if (offset[key] < 0)
                    continue;
                r += (dx ? x - ix : 1 - (x - ix)) * (dy ? y - iy : 1 - (y - iy)) *
                    (dz ? z - iz : 1 - (z - iz)) *
                    data[offset[key] + (c % 4 * 4 + b % 4) * 4 + a % 4];
            }
    return r;
}

static int check_stack(void) {
    const HxStackBackend *api = hx_texture_backend();
    uint8_t bytes[512], output[31 * 9 * 9];
    int64_t offsets[8];
    for (int k = 0; k < 8; k++) {
        offsets[k] = k == 3 ? -1 : k * 64;
        for (int i = 0; i < 64; i++)
            bytes[k * 64 + i] = (k * 13 + i * 3) % 256;
    }
    float planes[7][9];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) {
            int i = 3 * r + c;
            planes[0][i] = 1;
            planes[1][i] = c * 3 + .137f;
            planes[2][i] = r * 3 + .319f;
            planes[3][i] = 3.61f;
            planes[4][i] = planes[5][i] = 0;
            planes[6][i] = 1;
        }
    HxStackStore store = {{4, 4, 4}, {2, 2, 2}, bytes, offsets, sizeof(bytes)};
    HxStackGrid grid = {planes[0], 3, 3, 4, 31, output};
    void *cache = api->open(&store, 512);
    if (!cache || api->sample(cache, &grid))
        return 1;
    for (int l = 0; l < 31; l++)
        for (int y = 0; y < 9; y++)
            for (int x = 0; x < 9; x++) {
                double v = sample(bytes, offsets, fmin(x / 4., 1.999999) * 3 + .137,
                    fmin(y / 4., 1.999999) * 3 + .319, 3.61 + l - 15);
                if (abs((int)lrint(v) - output[(l * 9 + y) * 9 + x]) > 1)
                    return 1;
            }
    planes[0][0] = 0;
    if (api->sample(cache, &grid))
        return 1;
    for (int l = 0; l < 31; l++)
        if (output[l * 81])
            return 1;
    api->close(cache);
    return 0;
}

int main(void) {
    if (check_flow() || check_parallel_draws()) {
        fputs("certified energy or draw-vote mismatch\n", stderr);
        return 1;
    }
    if (check_stack()) {
        fputs("texture depth stack mismatch\n", stderr);
        return 1;
    }
    puts("CUDA certified winding, draw-vote and sparse texture fixtures passed");
    return 0;
}
