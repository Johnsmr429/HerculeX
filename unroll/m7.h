#ifndef M7PLUS_H
#define M7PLUS_H

#include <fcntl.h>
#include <json-c/json.h>
#include <math.h>
#include <openssl/sha.h>
#include "volume_u8.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define M7_MAX_STAGES 8
#define M7_MAX_BLOCKS 8

typedef struct {
    const float *data;
    int64_t shape[5];
    int dims;
} M7Tensor;

typedef struct {
    int stride, pool;
    char conv1[96], norm1[96], conv2[96], norm2[96], skip_conv[96], skip_norm[96];
} M7Block;

typedef struct {
    char up[96], conv[96], norm[96];
} M7Decoder;

typedef struct {
    int patch, stages, blocks[M7_MAX_STAGES], channels[M7_MAX_STAGES], decoders;
    float lower, upper, mean, std, eps, slope;
    char stem_conv[96], stem_norm[96], head[96];
    M7Block block[M7_MAX_STAGES][M7_MAX_BLOCKS];
    M7Decoder decoder[M7_MAX_STAGES];
    json_object *index;
    char weights_hash[65], spec_hash[65];
    const uint8_t *base;
    size_t bytes;
} M7Net;

typedef struct {
    const char *name;
    int (*open)(const M7Net *net, int fp32);
    int (*forward)(const float *input, float *logits);
} M7Lane;

static void m7_die(const char *what, const char *detail) {
    fprintf(stderr, "m7+: %s %s\n", what, detail ? detail : "");
    exit(1);
}

static double m7_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void m7_hash(const void *data, size_t size, char text[65]) {
    unsigned char digest[32];
    SHA256((const unsigned char *)data, size, digest);
    for (int i = 0; i < 32; i++)
        snprintf(text + 2 * i, 3, "%02x", digest[i]);
}

static M7Tensor m7_tensor(const M7Net *n, const char *name) {
    json_object *entry = NULL, *offsets = NULL, *shape = NULL;
    if (!json_object_object_get_ex(n->index, name, &entry) ||
        !json_object_object_get_ex(entry, "data_offsets", &offsets) ||
        !json_object_object_get_ex(entry, "shape", &shape))
        m7_die("no tensor", name);
    M7Tensor t = {0};
    if (!json_object_is_type(shape, json_type_array) ||
        !json_object_is_type(offsets, json_type_array) || json_object_array_length(offsets) != 2 ||
        json_object_array_length(shape) > 5 ||
        (!json_object_object_get(entry, "dtype") ||
            strcmp(json_object_get_string(json_object_object_get(entry, "dtype")), "F32")))
        m7_die("invalid tensor", name);
    int64_t lo = json_object_get_int64(json_object_array_get_idx(offsets, 0)),
            hi = json_object_get_int64(json_object_array_get_idx(offsets, 1));
    if (lo < 0 || hi <= lo || (uint64_t)hi > n->bytes || lo % 4 || hi % 4)
        m7_die("invalid tensor extent", name);
    size_t elements = 1;
    t.dims = (int)json_object_array_length(shape);
    for (int d = 0; d < t.dims; d++) {
        t.shape[d] = json_object_get_int64(json_object_array_get_idx(shape, d));
        if (t.shape[d] <= 0 || elements > (size_t)(hi - lo) / 4 / t.shape[d])
            m7_die("invalid tensor shape", name);
        elements *= t.shape[d];
    }
    if (elements != (size_t)(hi - lo) / 4)
        m7_die("tensor size mismatch", name);
    t.data = (const float *)(n->base + lo);
    return t;
}

static const char *m7_str(json_object *o, const char *a, const char *b, const char *c) {
    json_object *v = o;
    const char *keys[3] = {a, b, c};
    for (int k = 0; k < 3 && keys[k]; k++)
        if (!json_object_object_get_ex(v, keys[k], &v))
            return "";
    return json_object_get_string(v);
}

static double m7_num(json_object *o, const char *a, const char *b) {
    json_object *v = o;
    if (!json_object_object_get_ex(v, a, &v) || (b && !json_object_object_get_ex(v, b, &v)))
        m7_die("missing spec field", a);
    return json_object_get_double(v);
}

static void m7_copy(char *dst, const char *src) { snprintf(dst, 96, "%s", src); }

static void m7_load(M7Net *n, const char *spec_path, const char *weights_path) {
    json_object *spec = json_object_from_file(spec_path);
    if (!spec)
        m7_die("cannot read", spec_path);
    int fd = open(weights_path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st))
        m7_die("cannot open", weights_path);
    n->bytes = (size_t)st.st_size;
    const uint8_t *map = (const uint8_t *)mmap(NULL, n->bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED)
        m7_die("cannot map", weights_path);
    uint64_t header = 0;
    if (n->bytes < 8)
        m7_die("invalid weights", weights_path);
    memcpy(&header, map, 8);
    if (header > n->bytes - 8 || header > (100U << 20))
        m7_die("invalid weights header", weights_path);
    m7_hash(map, n->bytes, n->weights_hash);
    const char *description = json_object_to_json_string_ext(spec, JSON_C_TO_STRING_PLAIN);
    m7_hash(description, strlen(description), n->spec_hash);
    n->bytes -= 8 + header;
    char *text = (char *)malloc(header + 1);
    memcpy(text, map + 8, header);
    text[header] = 0;
    n->index = json_tokener_parse(text);
    free(text);
    n->base = map + 8 + header;
    n->patch = (int)m7_num(spec, "patch", NULL);
    n->lower = (float)m7_num(spec, "input", "lower");
    n->upper = (float)m7_num(spec, "input", "upper");
    n->mean = (float)m7_num(spec, "input", "mean");
    n->std = (float)m7_num(spec, "input", "std");
    n->eps = (float)m7_num(spec, "eps", NULL);
    n->slope = (float)m7_num(spec, "negative_slope", NULL);
    m7_copy(n->stem_conv, m7_str(spec, "stem", "conv", "weight"));
    m7_copy(n->stem_norm, m7_str(spec, "stem", "norm", "weight"));
    m7_copy(n->head, m7_str(spec, "head", "weight", NULL));
    json_object *stages = json_object_object_get(spec, "stages");
    n->stages = (int)json_object_array_length(stages);
    if (n->stages < 1 || n->stages > M7_MAX_STAGES)
        m7_die("invalid stages", spec_path);
    for (int s = 0; s < n->stages; s++) {
        json_object *stage = json_object_array_get_idx(stages, s);
        n->blocks[s] = (int)json_object_array_length(stage);
        if (n->blocks[s] < 1 || n->blocks[s] > M7_MAX_BLOCKS)
            m7_die("invalid blocks", spec_path);
        for (int b = 0; b < n->blocks[s]; b++) {
            json_object *blk = json_object_array_get_idx(stage, b);
            M7Block *k = &n->block[s][b];
            json_object *v = NULL;
            json_object_object_get_ex(
                json_object_object_get(json_object_object_get(blk, "conv1"), "conv"), "stride", &v);
            k->stride = json_object_get_int(v);
            k->pool = json_object_get_boolean(
                json_object_object_get(json_object_object_get(blk, "skip"), "pool"));
            m7_copy(k->conv1, m7_str(blk, "conv1", "conv", "weight"));
            m7_copy(k->norm1, m7_str(blk, "conv1", "norm", "weight"));
            m7_copy(k->conv2, m7_str(blk, "conv2", "conv", "weight"));
            m7_copy(k->norm2, m7_str(blk, "conv2", "norm", "weight"));
            m7_copy(k->skip_conv, m7_str(blk, "skip", "conv", "weight"));
            m7_copy(k->skip_norm, m7_str(blk, "skip", "norm", "weight"));
        }
        n->channels[s] = (int)m7_tensor(n, n->block[s][0].conv1).shape[0];
    }
    json_object *decoders = json_object_object_get(spec, "decoder");
    n->decoders = (int)json_object_array_length(decoders);
    if (n->decoders != n->stages - 1)
        m7_die("invalid decoder", spec_path);
    for (int d = 0; d < n->decoders; d++) {
        json_object *dec = json_object_array_get_idx(decoders, d);
        m7_copy(n->decoder[d].up, m7_str(dec, "up", "weight", NULL));
        m7_copy(n->decoder[d].conv, m7_str(dec, "block", "conv", "weight"));
        m7_copy(n->decoder[d].norm, m7_str(dec, "block", "norm", "weight"));
    }
    json_object_put(spec);
}

static M7Tensor m7_bias_of(const M7Net *n, const char *weight) {
    char name[128];
    snprintf(name, sizeof(name), "%.*sbias", (int)(strlen(weight) - 6), weight);
    return m7_tensor(n, name);
}

static float *m7_conv_oidhw(const M7Tensor *w) {
    int64_t o = w->shape[0], d = w->shape[1], h = w->shape[2], x = w->shape[3], i = w->shape[4];
    float *out = (float *)malloc((size_t)(o * i * d * h * x) * sizeof(float));
    for (int64_t a = 0; a < o; a++)
        for (int64_t c = 0; c < i; c++)
            for (int64_t k = 0; k < d * h * x; k++)
                out[(a * i + c) * d * h * x + k] = w->data[(a * d * h * x + k) * i + c];
    return out;
}

static float *m7_up_oidhw(const M7Tensor *w) {
    int64_t ci = w->shape[0], co = w->shape[4];
    float *out = (float *)malloc((size_t)(ci * co * 8) * sizeof(float));
    for (int64_t a = 0; a < ci; a++)
        for (int64_t c = 0; c < co; c++)
            for (int k = 0; k < 8; k++)
                out[(a * co + c) * 8 + k] = w->data[(a * 8 + k) * co + c];
    return out;
}

static float *m7_head_oidhw(const M7Tensor *w) {
    int64_t ci = w->shape[0], co = w->shape[1];
    float *out = (float *)malloc((size_t)(ci * co) * sizeof(float));
    for (int64_t a = 0; a < ci; a++)
        for (int64_t c = 0; c < co; c++)
            out[c * ci + a] = w->data[a * co + c];
    return out;
}

static int m7_box(const char *text, int64_t *lo, int64_t *hi) {
    long long v[6];
    if (sscanf(text, "%lld:%lld,%lld:%lld,%lld:%lld", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) !=
        6)
        return -1;
    for (int a = 0; a < 3; a++) {
        lo[a] = v[2 * a];
        hi[a] = v[2 * a + 1];
        if (lo[a] < 0 || hi[a] <= lo[a])
            return -1;
    }
    return 0;
}

static int m7_starts(int64_t lo, int64_t hi, int patch, int64_t *starts) {
    int count = 0;
    if (hi - lo <= patch) {
        starts[0] = lo;
        return 1;
    }
    if ((hi - lo - 1) / patch >= 4096)
        m7_die("too many tiles", "CT box");
    for (int64_t p = lo; p + patch <= hi; p += patch)
        starts[count++] = p;
    if (!count || starts[count - 1] + patch < hi)
        starts[count++] = hi - patch;
    return count;
}

static void m7_owned(const int64_t *starts, int k, int patch, int64_t *from, int64_t *to) {
    *from = k ? (starts[k] > starts[k - 1] + patch ? starts[k] : starts[k - 1] + patch) : starts[k];
    *to = starts[k] + patch;
}

typedef struct {
    int64_t lo[3], hi[3], starts[3][4096];
    int count[3];
    VolumeU8 out;
    json_object *hashes;
} M7Previous;

static int m7_previous_tile(
    const M7Previous *p, int patch, const int64_t *origin, const int64_t *from, const int64_t *to) {
    for (int a = 0; a < 3; a++) {
        int k = 0;
        while (k < p->count[a] && p->starts[a][k] != origin[a])
            k++;
        if (k == p->count[a])
            return 0;
        int64_t f, t;
        m7_owned(p->starts[a], k, patch, &f, &t);
        if (from[a] < f || to[a] > t || to[a] > p->hi[a])
            return 0;
    }
    return 1;
}

static void m7_flip(const float *src, float *dst, int P, int flags) {
    for (int z = 0; z < P; z++)
        for (int y = 0; y < P; y++)
            for (int x = 0; x < P; x++) {
                int a = flags & 1 ? P - 1 - z : z, b = flags & 2 ? P - 1 - y : y,
                    c = flags & 4 ? P - 1 - x : x;
                dst[((size_t)z * P + y) * P + x] = src[((size_t)a * P + b) * P + c];
            }
}

static int m7_forward(
    const M7Lane *lane, int mirror, int P, float *input, float *logits, float *scratch) {
    if (!mirror)
        return lane->forward(input, logits);
    size_t cube = (size_t)P * P * P;
    float *flipped = scratch, *out = scratch + cube, *back = scratch + 3 * cube;
    memset(logits, 0, 2 * cube * sizeof(float));
    for (int flags = 0; flags < 8; flags++) {
        m7_flip(input, flipped, P, flags);
        if (lane->forward(flipped, out))
            return -1;
        for (int ch = 0; ch < 2; ch++) {
            m7_flip(out + ch * cube, back, P, flags);
            for (size_t v = 0; v < cube; v++)
                logits[ch * cube + v] += back[v] / 8.0f;
        }
    }
    return 0;
}

static int m7_usage(void) {
    fputs("Usage: m7-predict --ct CT.npy --box z0:z1,y0:y1,x0:x1 --out OUT.npy [--spec m7.json] "
          "[--weights "
          "m7.safetensors]\n"
          "              [--air 64] [--threshold P] [--reuse PREV.npy] [--mirror] [--fp32] "
          "[--patch N] [--logits FILE]\n",
        stderr);
    return 2;
}

static int m7_main(int argc, char **argv, const M7Lane *lane) {
    const char *ct_path = NULL, *box_text = NULL, *out_path = NULL, *reuse = NULL, *dump = NULL;
    const char *spec_path = NULL, *weights_path = NULL;
    int air = 64, fp32 = 0, patch = 0, mirror = 0;
    double threshold = -1;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--fp32") || !strcmp(a, "--mirror")) {
            *(a[2] == 'f' ? &fp32 : &mirror) = 1;
            continue;
        }
        if (!v)
            return m7_usage();
        if (!strcmp(a, "--ct"))
            ct_path = v;
        else if (!strcmp(a, "--box"))
            box_text = v;
        else if (!strcmp(a, "--out"))
            out_path = v;
        else if (!strcmp(a, "--spec"))
            spec_path = v;
        else if (!strcmp(a, "--weights"))
            weights_path = v;
        else if (!strcmp(a, "--air"))
            air = atoi(v);
        else if (!strcmp(a, "--threshold"))
            threshold = atof(v);
        else if (!strcmp(a, "--reuse"))
            reuse = v;
        else if (!strcmp(a, "--patch"))
            patch = atoi(v);
        else if (!strcmp(a, "--logits"))
            dump = v;
        else
            return m7_usage();
        i++;
    }
    int64_t lo[3], hi[3];
    if (!ct_path || !box_text || !out_path || !weights_path || !spec_path ||
        m7_box(box_text, lo, hi))
        return m7_usage();
    VolumeU8 ct = {0};
    if (!volume_u8_open(ct_path, &ct, 0))
        m7_die("cannot read a uint8 volume from", ct_path);
    for (int a = 0; a < 3; a++)
        if (ct.shape[a] != hi[a] - lo[a])
            m7_die("the CT does not match the box", box_text);
    double t0 = m7_now();
    M7Net net = {0};
    m7_load(&net, spec_path, weights_path);
    if (patch > 0)
        net.patch = patch;
    const int P = net.patch;
    if (P < 32 || P > 512 || P % 32 || air < 0 || air > 255 || !isfinite(threshold) ||
        threshold > 1 || (threshold < 0 && threshold != -1) || (reuse && !strcmp(reuse, out_path)))
        return m7_usage();
    char method[384];
    snprintf(method, sizeof(method), "%s/%s/%s/%d/%d/%d/%d/%.17g", net.spec_hash, net.weights_hash,
        lane->name, P, air, fp32, mirror, threshold);
    if (lane->open(&net, fp32))
        m7_die("the GPU lane did not open", lane->name);
    double opened = m7_now();
    M7Previous *prev = NULL;
    if (reuse) {
        prev = (M7Previous *)calloc(1, sizeof(*prev));
        char path[4096];
        snprintf(path, sizeof(path), "%.*s.json", (int)(strlen(reuse) - 4), reuse);
        json_object *rec = json_object_from_file(path), *box = NULL;
        if (!rec || !json_object_object_get_ex(rec, "box", &box) ||
            m7_box(json_object_get_string(box), prev->lo, prev->hi) ||
            !volume_u8_open(reuse, &prev->out, 0))
            m7_die("cannot read the previous output", reuse);
        if (strcmp(method, m7_str(rec, "method", NULL, NULL)))
            m7_die("incompatible previous prediction", reuse);
        json_object *tiles = json_object_object_get(rec, "tiles");
        prev->hashes = json_object_new_object();
        for (size_t t = 0; t < json_object_array_length(tiles); t++) {
            json_object *tile = json_object_array_get_idx(tiles, t);
            json_object_object_add(prev->hashes, m7_str(tile, "origin", NULL, NULL),
                json_object_get(json_object_object_get(tile, "input_sha256")));
        }
        for (int a = 0; a < 3; a++) {
            if (prev->out.shape[a] != prev->hi[a] - prev->lo[a])
                m7_die("invalid previous box", reuse);
            prev->count[a] = m7_starts(prev->lo[a], prev->hi[a], P, prev->starts[a]);
        }
        json_object_put(rec);
    }
    if (!volume_u8_create(out_path, ct.shape))
        m7_die("cannot create", out_path);
    VolumeU8 out = {0};
    if (!volume_u8_open(out_path, &out, 1))
        m7_die("cannot map", out_path);
    int64_t starts[3][4096];
    int count[3];
    for (int a = 0; a < 3; a++)
        count[a] = m7_starts(lo[a], hi[a], P, starts[a]);
    size_t cube = (size_t)P * P * P;
    float *input = (float *)malloc(cube * sizeof(float)),
          *logits = (float *)malloc(2 * cube * sizeof(float));
    uint8_t *raw = (uint8_t *)malloc(cube);
    float *scratch = mirror ? (float *)malloc(4 * cube * sizeof(float)) : NULL;
    const int64_t Y = ct.shape[1], X = ct.shape[2];
    json_object *tiles = json_object_new_array();
    int ran = 0, skipped = 0, reused = 0;
    uint8_t level = threshold >= 0 ? (uint8_t)lrint(threshold * 255.0) : 0;
    for (int i = 0; i < count[0]; i++)
        for (int j = 0; j < count[1]; j++)
            for (int k = 0; k < count[2]; k++) {
                int64_t origin[3] = {starts[0][i], starts[1][j], starts[2][k]}, from[3], to[3];
                const int idx[3] = {i, j, k};
                for (int a = 0; a < 3; a++) {
                    m7_owned(starts[a], idx[a], P, &from[a], &to[a]);
                    if (to[a] > hi[a])
                        to[a] = hi[a];
                }
                const char *state = "run";
                size_t above = 0;
                size_t width = (size_t)(hi[2] - origin[2] < P ? hi[2] - origin[2] : P);
                for (int z = 0; z < P; z++)
                    for (int y = 0; y < P; y++) {
                        int64_t iz = origin[0] - lo[0] + z, iy = origin[1] - lo[1] + y;
                        if (iz >= ct.shape[0])
                            iz = ct.shape[0] - 1;
                        if (iy >= Y)
                            iy = Y - 1;
                        const uint8_t *src = ct.data + (iz * Y + iy) * X + origin[2] - lo[2];
                        uint8_t *dst = raw + ((size_t)z * P + y) * P;
                        memcpy(dst, src, width);
                        memset(dst + width, dst[width - 1], P - width);
                        for (int x = 0; x < P; x++)
                            above += dst[x] >= air;
                    }
                char text[96], hash[65];
                snprintf(text, sizeof(text), "%lld,%lld,%lld", (long long)origin[0],
                    (long long)origin[1], (long long)origin[2]);
                m7_hash(raw, cube, hash);
                if (prev && !strcmp(hash, m7_str(prev->hashes, text, NULL, NULL)) &&
                    m7_previous_tile(prev, P, origin, from, to)) {
                    const int64_t PY = prev->out.shape[1], PX = prev->out.shape[2];
                    for (int64_t z = from[0]; z < to[0]; z++)
                        for (int64_t y = from[1]; y < to[1]; y++)
                            memcpy(
                                out.data + ((z - lo[0]) * Y + (y - lo[1])) * X + (from[2] - lo[2]),
                                prev->out.data + ((z - prev->lo[0]) * PY + (y - prev->lo[1])) * PX +
                                    (from[2] - prev->lo[2]),
                                (size_t)(to[2] - from[2]));
                    state = "reused";
                    reused++;
                } else {
                    if (above * 10000 < cube) {
                        state = "air";
                        skipped++;
                    } else {
                        for (size_t v = 0; v < cube; v++) {
                            float c = raw[v] < net.lower ? net.lower
                                : raw[v] > net.upper     ? net.upper
                                                         : (float)raw[v];
                            input[v] = (c - net.mean) / net.std;
                        }
                        if (m7_forward(lane, mirror, P, input, logits, scratch))
                            m7_die("the forward failed on", lane->name);
                        if (dump) {
                            FILE *f = fopen(dump, "wb");
                            if (!f || fwrite(logits, sizeof(float), 2 * cube, f) != 2 * cube ||
                                fclose(f))
                                m7_die("cannot write", dump);
                        }
                        for (int64_t z = from[0]; z < to[0]; z++)
                            for (int64_t y = from[1]; y < to[1]; y++)
                                for (int64_t x = from[2]; x < to[2]; x++) {
                                    size_t v =
                                        ((size_t)(z - origin[0]) * P + (size_t)(y - origin[1])) *
                                            P +
                                        (size_t)(x - origin[2]);
                                    float p = 1.0f / (1.0f + expf(logits[v] - logits[cube + v]));
                                    uint8_t q = (uint8_t)nearbyintf(p * 255.0f);
                                    out.data[((z - lo[0]) * Y + (y - lo[1])) * X + (x - lo[2])] =
                                        threshold >= 0 ? (q >= level ? 255 : 0) : q;
                                }
                        ran++;
                    }
                }
                json_object *tile = json_object_new_object();
                json_object_object_add(tile, "origin", json_object_new_string(text));
                json_object_object_add(tile, "input_sha256", json_object_new_string(hash));
                json_object_object_add(tile, "state", json_object_new_string(state));
                json_object_array_add(tiles, tile);
                fprintf(stderr, "\rm7+: tile %d of %d (%s)   ",
                    (int)json_object_array_length(tiles), count[0] * count[1] * count[2], state);
            }
    fputc('\n', stderr);
    msync(out.data - out.offset, out.bytes, MS_SYNC);
    double done = m7_now();
    json_object *rec = json_object_new_object();
    json_object_object_add(rec, "method", json_object_new_string(method));
    json_object_object_add(rec, "box", json_object_new_string(box_text));
    json_object_object_add(rec, "lane", json_object_new_string(lane->name));
    json_object_object_add(rec, "patch", json_object_new_int(P));
    json_object_object_add(rec, "precision", json_object_new_string(fp32 ? "fp32" : "default"));
    json_object_object_add(rec, "air", json_object_new_int(air));
    json_object_object_add(rec, "mirror", json_object_new_boolean(mirror));
    json_object_object_add(rec, "threshold", json_object_new_double(threshold));
    json_object_object_add(rec, "tiles_run", json_object_new_int(ran));
    json_object_object_add(rec, "tiles_air", json_object_new_int(skipped));
    json_object_object_add(rec, "tiles_reused", json_object_new_int(reused));
    json_object_object_add(rec, "open_seconds", json_object_new_double(opened - t0));
    json_object_object_add(rec, "predict_seconds", json_object_new_double(done - opened));
    json_object_object_add(rec, "tiles", tiles);
    char path[4096];
    snprintf(path, sizeof(path), "%.*s.json", (int)(strlen(out_path) - 4), out_path);
    if (json_object_to_file_ext(path, rec, JSON_C_TO_STRING_PRETTY))
        m7_die("cannot write", path);
    printf("m7+ %s: %d tiles run, %d air, %d reused in %.1f s (open %.1f s); wrote %s\n",
        lane->name, ran, skipped, reused, done - opened, opened - t0, out_path);
    return 0;
}

#endif
