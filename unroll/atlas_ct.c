#define _GNU_SOURCE
#include "atlas_ct.h"
#include "parallel_blocks.h"
#include <blosc.h>
#include <curl/curl.h>
#include <json-c/json.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <zlib.h>

typedef struct {
    uint8_t *data;
    size_t length, limit;
} Payload;
typedef struct {
    char *url, sep;
    int codec, workers;
    uint8_t fill;
    size_t bytes;
    int64_t shape[3];
    int32_t chunk[3];
    CURL **handles;
} Store;

static size_t receive(void *data, size_t size, size_t n, void *ctx) {
    Payload *b = ctx;
    if (size && n > (b->limit - b->length) / size)
        return 0;
    size *= n;
    memcpy(b->data + b->length, data, size);
    b->length += size;
    return size;
}

static int fetch(CURL *curl, const char *url, Payload *payload) {
    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, payload);
    for (int attempt = 0; attempt < 4; attempt++) {
        payload->length = 0;
        CURLcode code = curl_easy_perform(curl);
        long status = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
        if (code == CURLE_OK && (!status || status == 200))
            return 0;
        if (status == 404 || code == CURLE_FILE_COULDNT_READ_FILE)
            return 1;
        if ((status >= 400 && status < 500 && status != 429) || attempt == 3) {
            fprintf(stderr, "CT chunk %s: HTTP %ld (%s)\n", url, status, curl_easy_strerror(code));
            return -1;
        }
        sleep(1 << attempt);
    }
    return -1;
}

void hx_ct_close(void *ctx) {
    Store *s = ctx;
    if (!s)
        return;
    for (int i = 0; s->handles && i < s->workers; i++)
        if (s->handles[i])
            curl_easy_cleanup(s->handles[i]);
    free(s->handles);
    free(s->url);
    free(s);
    curl_global_cleanup();
}

void *hx_ct_open(const char *url, int workers) {
    if (!url || workers < 1 || workers > 256 || curl_global_init(CURL_GLOBAL_DEFAULT))
        return NULL;
    Store *s = calloc(1, sizeof(*s));
    if (!s) {
        curl_global_cleanup();
        return NULL;
    }
    s->url = strdup(url);
    s->workers = workers;
    s->handles = calloc(workers, sizeof(CURL *));
    s->sep = '.';
    if (!s->url || !s->handles)
        goto fail;
    for (int i = 0; i < workers; i++) {
        CURL *h = s->handles[i] = curl_easy_init();
        if (!h)
            goto fail;
        curl_easy_setopt(h, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(h, CURLOPT_CONNECTTIMEOUT, 15L);
        curl_easy_setopt(h, CURLOPT_TIMEOUT, 90L);
        curl_easy_setopt(h, CURLOPT_FOLLOWLOCATION, 1L);
        curl_easy_setopt(h, CURLOPT_WRITEFUNCTION, receive);
    }
    char *meta = NULL;
    if (asprintf(&meta, "%s/.zarray", url) < 0)
        goto fail;
    uint8_t data[16385];
    Payload body = {data, 0, sizeof(data) - 1};
    int rc = fetch(s->handles[0], meta, &body);
    free(meta);
    if (rc)
        goto fail;
    data[body.length] = 0;
    json_object *root = json_tokener_parse((char *)data), *v = NULL;
    if (!root)
        goto fail;
    json_object *shape = json_object_object_get(root, "shape"),
                *chunk = json_object_object_get(root, "chunks");
    const char *dtype = json_object_get_string(json_object_object_get(root, "dtype"));
    const char *order = json_object_get_string(json_object_object_get(root, "order"));
    int valid = json_object_get_int(json_object_object_get(root, "zarr_format")) == 2 && dtype &&
        (!strcmp(dtype, "|u1") || !strcmp(dtype, "<u1") || !strcmp(dtype, ">u1")) && order &&
        !strcmp(order, "C") && json_object_is_type(shape, json_type_array) &&
        json_object_is_type(chunk, json_type_array) && json_object_array_length(shape) == 3 &&
        json_object_array_length(chunk) == 3 && !json_object_object_get(root, "filters");
    s->bytes = 1;
    for (int a = 0; a < 3 && valid; a++) {
        s->shape[a] = json_object_get_int64(json_object_array_get_idx(shape, a));
        int64_t side = json_object_get_int64(json_object_array_get_idx(chunk, a));
        valid = s->shape[a] > 0 && s->shape[a] <= INT_MAX && side > 0 &&
            (uint64_t)side <= (INT_MAX - 65536) / s->bytes;
        if (valid) {
            s->chunk[a] = side;
            s->bytes *= side;
        }
    }
    if (json_object_object_get_ex(root, "dimension_separator", &v)) {
        const char *sep = json_object_get_string(v);
        valid = valid && sep && (!strcmp(sep, ".") || !strcmp(sep, "/"));
        if (valid)
            s->sep = sep[0];
    }
    int fill = json_object_get_int(json_object_object_get(root, "fill_value"));
    valid = valid && fill >= 0 && fill < 256;
    s->fill = (uint8_t)fill;
    json_object *codec = json_object_object_get(root, "compressor");
    if (codec) {
        const char *id = json_object_get_string(json_object_object_get(codec, "id"));
        if (id && !strcmp(id, "blosc"))
            s->codec = 1;
        else if (id && (!strcmp(id, "gzip") || !strcmp(id, "zlib")))
            s->codec = 2;
        else
            valid = 0;
    }
    json_object_put(root);
    if (valid)
        return s;
    fprintf(stderr, "unsupported Atlas CT array at %s\n", url);
fail:
    hx_ct_close(s);
    return NULL;
}

int hx_ct_info(void *ctx, int64_t shape[3], int chunk[3], uint8_t *fill) {
    Store *s = ctx;
    if (!s)
        return -1;
    memcpy(shape, s->shape, sizeof(s->shape));
    memcpy(chunk, s->chunk, sizeof(s->chunk));
    *fill = s->fill;
    return 0;
}

typedef struct {
    Store *s;
    const int *keys;
    uint8_t *out;
    int count, next, failed;
} Batch;
static void read_worker(void *ctx, size_t worker) {
    Batch *b = ctx;
    Store *s = b->s;
    size_t limit = compressBound(s->bytes) + BLOSC_MAX_OVERHEAD + 64;
    Payload body = {malloc(limit), 0, limit};
    int failed = !body.data;
    while (!failed && !__atomic_load_n(&b->failed, __ATOMIC_RELAXED)) {
        int i = __atomic_fetch_add(&b->next, 1, __ATOMIC_RELAXED);
        if (i >= b->count)
            break;
        const int *p = b->keys + 3 * (size_t)i;
        char *url = NULL;
        if (asprintf(&url, "%s/%d%c%d%c%d", s->url, p[0], s->sep, p[1], s->sep, p[2]) < 0) {
            failed = 1;
            break;
        }
        int rc = fetch(s->handles[worker], url, &body);
        free(url);
        uint8_t *out = b->out + (size_t)i * s->bytes;
        if (rc < 0) {
            failed = 1;
            break;
        }
        if (rc) {
            memset(out, s->fill, s->bytes);
            continue;
        }
        if (s->codec == 1) {
            size_t decoded = 0;
            failed = blosc_cbuffer_validate(body.data, body.length, &decoded) ||
                decoded != s->bytes ||
                blosc_decompress_ctx(body.data, out, s->bytes, 1) != (int)s->bytes;
        } else if (s->codec == 2) {
            z_stream z = {.next_in = body.data,
                .avail_in = (uInt)body.length,
                .next_out = out,
                .avail_out = (uInt)s->bytes};
            if (inflateInit2(&z, 15 + 32) != Z_OK)
                failed = 1;
            else {
                failed = inflate(&z, Z_FINISH) != Z_STREAM_END || z.total_out != s->bytes;
                inflateEnd(&z);
            }
        } else if (body.length == s->bytes)
            memcpy(out, body.data, s->bytes);
        else
            failed = 1;
    }
    if (failed)
        __atomic_store_n(&b->failed, 1, __ATOMIC_RELAXED);
    free(body.data);
}

int hx_ct_read(void *ctx, const int *keys, int n, uint8_t *out) {
    Store *s = ctx;
    if (!s || !keys || !out || n < 0)
        return -1;
    for (int i = 0; i < n; i++)
        for (int d = 0; d < 3; d++) {
            int k = keys[(size_t)i * 3 + d];
            if (k < 0 || (int64_t)k * s->chunk[d] >= s->shape[d])
                return -1;
        }
    Batch b = {s, keys, out, n, 0, 0};
    each_block(n < s->workers ? n : s->workers, &b, read_worker);
    return b.failed ? -1 : 0;
}

int hx_ct_region(const int32_t chunk[3], const int32_t start[3], const int32_t extent[3],
    const int32_t shape[3], const uint8_t *const *bricks, uint8_t *out) {
    int count[3];
    size_t bytes = 1;
    if (!chunk || !start || !extent || !shape || !bricks || !out)
        return -1;
    for (int a = 0; a < 3; a++) {
        if (chunk[a] < 1 || start[a] < 0 || start[a] >= chunk[a] || extent[a] < 1 ||
            extent[a] > shape[a] || start[a] > INT_MAX - extent[a] ||
            (size_t)shape[a] > SIZE_MAX / bytes)
            return -1;
        bytes *= shape[a];
        count[a] = 1 + (start[a] + extent[a] - 1) / chunk[a];
    }
    int any = 0;
    for (int z = 0; z < shape[0]; z++)
        for (int y = 0; y < shape[1]; y++) {
            int gz = start[0] + (z < extent[0] ? z : extent[0] - 1),
                gy = start[1] + (y < extent[1] ? y : extent[1] - 1);
            size_t row = ((size_t)(gz % chunk[0]) * chunk[1] + gy % chunk[1]) * chunk[2];
            size_t key = ((size_t)(gz / chunk[0]) * count[1] + gy / chunk[1]) * count[2];
            uint8_t *dst = out + ((size_t)z * shape[1] + y) * shape[2];
            for (int x = 0; x < extent[2];) {
                int gx = start[2] + x, n = chunk[2] - gx % chunk[2];
                if (n > extent[2] - x)
                    n = extent[2] - x;
                const uint8_t *brick = bricks[key + gx / chunk[2]];
                if (brick) {
                    memcpy(dst + x, brick + row + gx % chunk[2], n);
                    if (!any)
                        for (int j = 0; j < n; j++)
                            any |= dst[x + j];
                } else
                    memset(dst + x, 0, n);
                x += n;
            }
            memset(dst + extent[2], dst[extent[2] - 1], shape[2] - extent[2]);
        }
    return !!any;
}
