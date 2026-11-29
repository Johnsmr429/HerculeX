#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <vector>

#include "../m7.h"

#define CHECK(call)                                                                                \
    do {                                                                                           \
        if ((call) != 0) {                                                                         \
            fprintf(stderr, "m7+: %s failed at %s:%d\n", #call, __FILE__, __LINE__);               \
            return -1;                                                                             \
        }                                                                                          \
    } while (0)

typedef struct {
    void *data;
    int c, d;
} Act;

typedef struct {
    void *w;
    const float *gamma, *beta;
    float *gamma_dev, *beta_dev, *bias_dev;
    int k, c, size, stride, pad;
} Layer;

static const M7Net *net;
static cudnnHandle_t dnn;
static cudnnDataType_t dtype;
static size_t esize;
static int half_mode;
static void *workspace;
static size_t workspace_bytes;
static double *partial;
static float *stats_dev;
static std::vector<std::pair<size_t, void *>> pool;

static void *take(size_t bytes) {
    for (size_t i = 0; i < pool.size(); i++)
        if (pool[i].first == bytes) {
            void *p = pool[i].second;
            pool.erase(pool.begin() + (long)i);
            return p;
        }
    void *p = NULL;
    if (cudaMalloc(&p, bytes) != cudaSuccess)
        return NULL;
    return p;
}

static void give(Act *a) {
    if (a->data)
        pool.push_back({(size_t)a->c * a->d * a->d * a->d * esize, a->data});
    a->data = NULL;
}

static Act make(int c, int d) {
    Act a = {take((size_t)c * d * d * d * esize), c, d};
    return a;
}

template <typename T> __device__ inline float load(const T *p, size_t i) { return (float)p[i]; }
template <> __device__ inline float load<__half>(const __half *p, size_t i) {
    return __half2float(p[i]);
}
template <typename T> __device__ inline void store(T *p, size_t i, float v) { p[i] = (T)v; }
template <> __device__ inline void store<__half>(__half *p, size_t i, float v) {
    p[i] = __float2half(v);
}

template <typename T> __global__ void k_stats(const T *x, size_t n, int slices, double *partial) {
    int c = blockIdx.x, s = blockIdx.y;
    size_t per = (n + slices - 1) / slices, from = s * per, to = from + per < n ? from + per : n;
    double sum = 0, sq = 0;
    for (size_t i = from + threadIdx.x; i < to; i += blockDim.x) {
        float v = load(x + (size_t)c * n, i);
        sum += v;
        sq += (double)v * v;
    }
    __shared__ double a[256], b[256];
    a[threadIdx.x] = sum;
    b[threadIdx.x] = sq;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k /= 2) {
        if (threadIdx.x < k) {
            a[threadIdx.x] += a[threadIdx.x + k];
            b[threadIdx.x] += b[threadIdx.x + k];
        }
        __syncthreads();
    }
    if (!threadIdx.x) {
        partial[((size_t)c * slices + s) * 2] = a[0];
        partial[((size_t)c * slices + s) * 2 + 1] = b[0];
    }
}

__global__ void k_finish(const double *partial, int slices, size_t n, float eps, float *stats) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= (int)gridDim.x * (int)blockDim.x)
        return;
    double sum = 0, sq = 0;
    for (int s = 0; s < slices; s++) {
        sum += partial[((size_t)c * slices + s) * 2];
        sq += partial[((size_t)c * slices + s) * 2 + 1];
    }
    double mean = sum / n, var = sq / n - mean * mean;
    stats[2 * c] = (float)mean;
    stats[2 * c + 1] = (float)(1.0 / sqrt((var > 0 ? var : 0) + eps));
}

template <typename T>
__global__ void k_norm(T *x, const T *residual, size_t n, int channels, const float *stats,
    const float *gamma, const float *beta, float slope, int act) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n * channels)
        return;
    int c = (int)(i / n);
    float v = (load(x, i) - stats[2 * c]) * stats[2 * c + 1] * gamma[c] + beta[c];
    if (residual)
        v += load(residual, i);
    if (act && v < 0)
        v *= slope;
    store(x, i, v);
}

template <typename T> __global__ void k_pool(const T *x, T *y, int channels, int d) {
    int h = d / 2;
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x, n = (size_t)h * h * h;
    if (i >= n * channels)
        return;
    size_t c = i / n, r = i % n;
    int z = (int)(r / ((size_t)h * h)), yy = (int)(r / h % h), xx = (int)(r % h);
    float sum = 0;
    for (int a = 0; a < 8; a++)
        sum += load(
            x, ((c * d + 2 * z + (a >> 2)) * d + 2 * yy + (a >> 1 & 1)) * d + 2 * xx + (a & 1));
    store(y, i, sum / 8.0f);
}

template <typename T> __global__ void k_bias(T *x, size_t n, int channels, const float *bias) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n * channels)
        store(x, i, load(x, i) + bias[i / n]);
}

template <typename T> __global__ void k_to_float(const T *x, float *y, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        y[i] = load(x, i);
}

template <typename T> __global__ void k_from_float(const float *x, T *y, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        store(y, i, x[i]);
}

static unsigned blocks(size_t n) { return (unsigned)((n + 255) / 256); }

static float *upload_floats(const float *host, size_t count) {
    float *dev = NULL;
    if (cudaMalloc(&dev, count * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(dev, host, count * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
        return NULL;
    return dev;
}

static void *upload_weights(const float *host, size_t count) {
    float *f = upload_floats(host, count);
    if (!half_mode || !f)
        return f;
    void *h = NULL;
    cudaMalloc(&h, count * sizeof(__half));
    k_from_float<__half><<<blocks(count), 256>>>(f, (__half *)h, count);
    cudaDeviceSynchronize();
    cudaFree(f);
    return h;
}

static Layer conv_layer(const char *name, int stride) {
    M7Tensor w = m7_tensor(net, name);
    Layer l = {};
    l.k = (int)w.shape[0];
    l.size = (int)w.shape[1];
    l.c = (int)w.shape[4];
    l.stride = stride;
    l.pad = l.size / 2;
    float *oidhw = m7_conv_oidhw(&w);
    l.w = upload_weights(oidhw, (size_t)l.k * l.c * l.size * l.size * l.size);
    free(oidhw);
    return l;
}

static void norm_of(Layer *l, const char *weight) {
    M7Tensor g = m7_tensor(net, weight), b = m7_bias_of(net, weight);
    l->gamma_dev = upload_floats(g.data, (size_t)g.shape[0]);
    l->beta_dev = upload_floats(b.data, (size_t)b.shape[0]);
}

static void descriptor(cudnnTensorDescriptor_t t, int c, int d) {
    int dims[5] = {1, c, d, d, d}, strides[5] = {c * d * d * d, d * d * d, d * d, d, 1};
    cudnnSetTensorNdDescriptor(t, dtype, 5, dims, strides);
}

static int run_conv(const Layer *l, const Act *x, Act *y, int transposed) {
    cudnnTensorDescriptor_t xd, yd;
    cudnnFilterDescriptor_t wd;
    cudnnConvolutionDescriptor_t cd;
    cudnnCreateTensorDescriptor(&xd);
    cudnnCreateTensorDescriptor(&yd);
    cudnnCreateFilterDescriptor(&wd);
    cudnnCreateConvolutionDescriptor(&cd);
    descriptor(xd, x->c, x->d);
    descriptor(yd, y->c, y->d);
    int fdims[5] = {transposed ? x->c : l->k, transposed ? y->c : l->c, l->size, l->size, l->size};
    cudnnSetFilterNdDescriptor(wd, dtype, CUDNN_TENSOR_NCHW, 5, fdims);
    int pad[3] = {l->pad, l->pad, l->pad}, stride[3] = {l->stride, l->stride, l->stride},
        dil[3] = {1, 1, 1};
    cudnnSetConvolutionNdDescriptor(
        cd, 3, pad, stride, dil, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT);
    cudnnSetConvolutionMathType(cd, half_mode ? CUDNN_TENSOR_OP_MATH : CUDNN_FMA_MATH);
    float one = 1, zero = 0;
    int found = 0, status = 0;
    if (!transposed) {
        cudnnConvolutionFwdAlgoPerf_t perf[8];
        cudnnGetConvolutionForwardAlgorithm_v7(dnn, xd, wd, cd, yd, 8, &found, perf);
        int pick = -1;
        for (int i = 0; i < found && pick < 0; i++)
            if (perf[i].status == CUDNN_STATUS_SUCCESS && perf[i].memory <= workspace_bytes)
                pick = i;
        status = pick < 0 ? -1
                          : (int)cudnnConvolutionForward(dnn, &one, xd, x->data, wd, l->w, cd,
                                perf[pick].algo, workspace, workspace_bytes, &zero, yd, y->data);
    } else {
        cudnnConvolutionBwdDataAlgoPerf_t perf[8];
        cudnnGetConvolutionBackwardDataAlgorithm_v7(dnn, wd, xd, cd, yd, 8, &found, perf);
        int pick = -1;
        for (int i = 0; i < found && pick < 0; i++)
            if (perf[i].status == CUDNN_STATUS_SUCCESS && perf[i].memory <= workspace_bytes)
                pick = i;
        status = pick < 0 ? -1
                          : (int)cudnnConvolutionBackwardData(dnn, &one, wd, l->w, xd, x->data, cd,
                                perf[pick].algo, workspace, workspace_bytes, &zero, yd, y->data);
    }
    cudnnDestroyTensorDescriptor(xd);
    cudnnDestroyTensorDescriptor(yd);
    cudnnDestroyFilterDescriptor(wd);
    cudnnDestroyConvolutionDescriptor(cd);
    return status;
}

static void run_norm(const Layer *l, Act *x, const Act *residual, int act) {
    size_t n = (size_t)x->d * x->d * x->d;
    int slices = (int)((n + 65535) / 65536);
    dim3 grid(x->c, slices);
    if (half_mode)
        k_stats<__half><<<grid, 256>>>((const __half *)x->data, n, slices, partial);
    else
        k_stats<float><<<grid, 256>>>((const float *)x->data, n, slices, partial);
    k_finish<<<x->c, 1>>>(partial, slices, n, net->eps, stats_dev);
    if (half_mode)
        k_norm<__half><<<blocks(n * x->c), 256>>>((__half *)x->data,
            residual ? (const __half *)residual->data : NULL, n, x->c, stats_dev, l->gamma_dev,
            l->beta_dev, net->slope, act);
    else
        k_norm<float><<<blocks(n * x->c), 256>>>((float *)x->data,
            residual ? (const float *)residual->data : NULL, n, x->c, stats_dev, l->gamma_dev,
            l->beta_dev, net->slope, act);
}

typedef struct {
    Layer c1, c2, skip;
    int pool, has_skip;
} Block;

static Layer stem, head;
static Block encoder[M7_MAX_STAGES][M7_MAX_BLOCKS];
static Layer up[M7_MAX_STAGES], dec[M7_MAX_STAGES];
static float *head_bias;
static Act input_act;
static float *logits_dev;

static int cuda_open(const M7Net *n, int fp32) {
    net = n;
    half_mode = !fp32;
    dtype = half_mode ? CUDNN_DATA_HALF : CUDNN_DATA_FLOAT;
    esize = half_mode ? 2 : 4;
    CHECK(cudnnCreate(&dnn));
    stem = conv_layer(n->stem_conv, 1);
    norm_of(&stem, n->stem_norm);
    for (int s = 0; s < n->stages; s++)
        for (int b = 0; b < n->blocks[s]; b++) {
            const M7Block *k = &n->block[s][b];
            Block *e = &encoder[s][b];
            e->c1 = conv_layer(k->conv1, k->stride);
            norm_of(&e->c1, k->norm1);
            e->c2 = conv_layer(k->conv2, 1);
            norm_of(&e->c2, k->norm2);
            e->pool = k->pool;
            e->has_skip = k->skip_conv[0] != 0;
            if (e->has_skip) {
                e->skip = conv_layer(k->skip_conv, 1);
                norm_of(&e->skip, k->skip_norm);
            }
        }
    for (int d = 0; d < n->decoders; d++) {
        M7Tensor w = m7_tensor(n, n->decoder[d].up), bias = m7_bias_of(n, n->decoder[d].up);
        float *oidhw = m7_up_oidhw(&w);
        up[d].k = (int)w.shape[0];
        up[d].c = (int)w.shape[4];
        up[d].size = 2;
        up[d].stride = 2;
        up[d].w = upload_weights(oidhw, (size_t)up[d].k * up[d].c * 8);
        up[d].bias_dev = upload_floats(bias.data, (size_t)bias.shape[0]);
        free(oidhw);
        dec[d] = conv_layer(n->decoder[d].conv, 1);
        norm_of(&dec[d], n->decoder[d].norm);
    }
    M7Tensor hw = m7_tensor(n, n->head), hb = m7_bias_of(n, n->head);
    float *h = m7_head_oidhw(&hw);
    head.k = (int)hw.shape[1];
    head.c = (int)hw.shape[0];
    head.size = 1;
    head.stride = 1;
    head.w = upload_weights(h, (size_t)head.k * head.c);
    free(h);
    head_bias = upload_floats(hb.data, (size_t)hb.shape[0]);
    workspace_bytes = (size_t)1 << 30;
    size_t cube = (size_t)n->patch * n->patch * n->patch;
    CHECK(cudaMalloc(&workspace, workspace_bytes));
    CHECK(cudaMalloc(&partial, (size_t)512 * 4096 * 2 * sizeof(double)));
    CHECK(cudaMalloc(&stats_dev, 2 * 512 * sizeof(float)));
    CHECK(cudaMalloc(&logits_dev, 2 * cube * sizeof(float)));
    input_act = make(1, n->patch);
    return input_act.data && stem.w && head.w ? 0 : -1;
}

static int cuda_forward(const float *input, float *logits) {
    const int P = net->patch;
    size_t cube = (size_t)P * P * P;
    CHECK(cudaMemcpy(logits_dev, input, cube * sizeof(float), cudaMemcpyHostToDevice));
    if (half_mode)
        k_from_float<__half><<<blocks(cube), 256>>>(logits_dev, (__half *)input_act.data, cube);
    else
        CHECK(
            cudaMemcpy(input_act.data, logits_dev, cube * sizeof(float), cudaMemcpyDeviceToDevice));
    Act x = make(stem.k, P);
    CHECK(run_conv(&stem, &input_act, &x, 0));
    run_norm(&stem, &x, NULL, 1);
    Act skips[M7_MAX_STAGES];
    for (int s = 0; s < net->stages; s++) {
        for (int b = 0; b < net->blocks[s]; b++) {
            Block *e = &encoder[s][b];
            int d = x.d / e->c1.stride;
            Act h = make(e->c1.k, d);
            CHECK(run_conv(&e->c1, &x, &h, 0));
            run_norm(&e->c1, &h, NULL, 1);
            Act g = make(e->c2.k, d);
            CHECK(run_conv(&e->c2, &h, &g, 0));
            give(&h);
            Act r = x;
            Act pooled = {NULL, 0, 0}, projected = {NULL, 0, 0};
            if (e->pool) {
                pooled = make(x.c, d);
                size_t total = (size_t)x.c * d * d * d;
                if (half_mode)
                    k_pool<__half><<<blocks(total), 256>>>(
                        (const __half *)x.data, (__half *)pooled.data, x.c, x.d);
                else
                    k_pool<float><<<blocks(total), 256>>>(
                        (const float *)x.data, (float *)pooled.data, x.c, x.d);
                r = pooled;
            }
            if (e->has_skip) {
                projected = make(e->skip.k, d);
                CHECK(run_conv(&e->skip, &r, &projected, 0));
                run_norm(&e->skip, &projected, NULL, 0);
                r = projected;
            }
            run_norm(&e->c2, &g, &r, 1);
            give(&pooled);
            give(&projected);
            if (!(b == 0 && s > 0))
                give(&x);
            x = g;
        }
        skips[s] = x;
    }
    skips[net->stages - 1].data = NULL;
    for (int k = 0; k < net->decoders; k++) {
        Act skip = skips[net->stages - 2 - k];
        Act cat = make(up[k].c + skip.c, skip.d);
        Act upped = {cat.data, up[k].c, skip.d};
        Layer t = up[k];
        t.pad = 0;
        CHECK(run_conv(&t, &x, &upped, 1));
        size_t n = (size_t)skip.d * skip.d * skip.d;
        if (half_mode)
            k_bias<__half>
                <<<blocks(n * upped.c), 256>>>((__half *)upped.data, n, upped.c, up[k].bias_dev);
        else
            k_bias<float>
                <<<blocks(n * upped.c), 256>>>((float *)upped.data, n, upped.c, up[k].bias_dev);
        CHECK(cudaMemcpy((char *)cat.data + n * upped.c * esize, skip.data, n * skip.c * esize,
            cudaMemcpyDeviceToDevice));
        give(&x);
        give(&skip);
        skips[net->stages - 2 - k].data = NULL;
        Act y = make(dec[k].k, skip.d);
        CHECK(run_conv(&dec[k], &cat, &y, 0));
        give(&cat);
        run_norm(&dec[k], &y, NULL, 1);
        x = y;
    }
    Act out = make(head.k, P);
    CHECK(run_conv(&head, &x, &out, 0));
    give(&x);
    if (half_mode) {
        k_bias<__half><<<blocks(2 * cube), 256>>>((__half *)out.data, cube, 2, head_bias);
        k_to_float<__half>
            <<<blocks(2 * cube), 256>>>((const __half *)out.data, logits_dev, 2 * cube);
    } else {
        k_bias<float><<<blocks(2 * cube), 256>>>((float *)out.data, cube, 2, head_bias);
        CHECK(cudaMemcpy(logits_dev, out.data, 2 * cube * sizeof(float), cudaMemcpyDeviceToDevice));
    }
    give(&out);
    for (int s = 0; s < net->stages; s++)
        if (skips[s].data)
            give(&skips[s]);
    CHECK(cudaMemcpy(logits, logits_dev, 2 * cube * sizeof(float), cudaMemcpyDeviceToHost));
    return 0;
}

int main(int argc, char **argv) {
    static const M7Lane lane = {"cuda", cuda_open, cuda_forward};
    return m7_main(argc, argv, &lane);
}
