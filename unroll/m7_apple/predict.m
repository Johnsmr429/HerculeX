#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include "../m7.h"

static MPSGraph *graph;
static MPSGraphTensor *placeholder, *result;
static MPSGraphExecutable *executable;
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLBuffer> in_buffer, out_buffer;
static const M7Net *net;
static int side, last;

static NSArray<NSNumber *> *dims(int c, int d) {
    return last ? @[ @1, @(d), @(d), @(d), @(c) ] : @[ @1, @(c), @(d), @(d), @(d) ];
}

static MPSGraphTensor *constant(const float *data, NSArray<NSNumber *> *shape, size_t count) {
    return [graph constantWithData:[NSData dataWithBytes:data length:count * sizeof(float)]
                             shape:shape
                          dataType:MPSDataTypeFloat32];
}

static MPSGraphTensor *channels(const M7Tensor *t) {
    return constant(t->data, dims((int)t->shape[0], 1), (size_t)t->shape[0]);
}

static MPSGraphConvolution3DOpDescriptor *descriptor(int stride, int pad) {
    return [MPSGraphConvolution3DOpDescriptor
        descriptorWithStrideInX:stride
                      strideInY:stride
                      strideInZ:stride
                dilationRateInX:1
                dilationRateInY:1
                dilationRateInZ:1
                         groups:1
                    paddingLeft:pad
                   paddingRight:pad
                     paddingTop:pad
                  paddingBottom:pad
                   paddingFront:pad
                    paddingBack:pad
                   paddingStyle:MPSGraphPaddingStyleExplicit
                     dataLayout:last ? MPSGraphTensorNamedDataLayoutNDHWC
                                     : MPSGraphTensorNamedDataLayoutNCDHW
                  weightsLayout:last ? MPSGraphTensorNamedDataLayoutDHWIO
                                     : MPSGraphTensorNamedDataLayoutOIDHW];
}

static MPSGraphTensor *conv(MPSGraphTensor *x, const char *name, int stride) {
    M7Tensor w = m7_tensor(net, name);
    int64_t o = w.shape[0], k = w.shape[1], i = w.shape[4], taps = k * k * k;
    float *data =
        last ? (float *)malloc((size_t)(o * taps * i) * sizeof(float)) : m7_conv_oidhw(&w);
    if (last)
        for (int64_t a = 0; a < o; a++)
            for (int64_t t = 0; t < taps; t++)
                for (int64_t c = 0; c < i; c++)
                    data[(t * i + c) * o + a] = w.data[(a * taps + t) * i + c];
    MPSGraphTensor *weights =
        constant(data, last ? @[ @(k), @(k), @(k), @(i), @(o) ] : @[ @(o), @(i), @(k), @(k), @(k) ],
            (size_t)(o *taps *i));
    free(data);
    return [graph convolution3DWithSourceTensor:x
                                  weightsTensor:weights
                                     descriptor:descriptor(stride, (int)w.shape[1] / 2)
                                           name:nil];
}

static MPSGraphTensor *norm(MPSGraphTensor *x, const char *weight, int act) {
    M7Tensor gamma = m7_tensor(net, weight), beta = m7_bias_of(net, weight);
    NSArray<NSNumber *> *axes = last ? @[ @1, @2, @3 ] : @[ @2, @3, @4 ];
    MPSGraphTensor *mean = [graph meanOfTensor:x axes:axes name:nil];
    MPSGraphTensor *var = [graph varianceOfTensor:x meanTensor:mean axes:axes name:nil];
    MPSGraphTensor *y = [graph normalizationWithTensor:x
                                            meanTensor:mean
                                        varianceTensor:var
                                           gammaTensor:channels(&gamma)
                                            betaTensor:channels(&beta)
                                               epsilon:net->eps
                                                  name:nil];
    return act ? [graph leakyReLUWithTensor:y alpha:net->slope name:nil] : y;
}

static MPSGraphTensor *pool(MPSGraphTensor *x, int c, int d) {
    int h = d / 2;
    MPSGraphTensor *r = [graph reshapeTensor:x
                                   withShape:last ? @[ @(h), @2, @(h), @2, @(h), @2, @(c) ]
                                                  : @[ @(c), @(h), @2, @(h), @2, @(h), @2 ]
                                        name:nil];
    r = [graph meanOfTensor:r axes:last ? @[ @1, @3, @5 ] : @[ @2, @4, @6 ] name:nil];
    return [graph reshapeTensor:r withShape:dims(c, h) name:nil];
}

static MPSGraphTensor *block(MPSGraphTensor *x, const M7Block *b, int cin, int d) {
    MPSGraphTensor *h = norm(conv(x, b->conv1, b->stride), b->norm1, 1);
    h = norm(conv(h, b->conv2, 1), b->norm2, 0);
    MPSGraphTensor *r = x;
    if (b->pool)
        r = pool(r, cin, d);
    if (b->skip_conv[0])
        r = norm(conv(r, b->skip_conv, 1), b->skip_norm, 0);
    return [graph leakyReLUWithTensor:[graph additionWithPrimaryTensor:h secondaryTensor:r name:nil]
                                alpha:net->slope
                                 name:nil];
}

static MPSGraphTensor *upsample(MPSGraphTensor *x, const char *name, int d) {
    M7Tensor w = m7_tensor(net, name), bias = m7_bias_of(net, name);
    int64_t ci = w.shape[0], co = w.shape[4];
    float *data = last ? (float *)malloc((size_t)(ci * co * 8) * sizeof(float)) : m7_up_oidhw(&w);
    if (last)
        for (int64_t a = 0; a < ci; a++)
            for (int t = 0; t < 8; t++)
                for (int64_t c = 0; c < co; c++)
                    data[(t * co + c) * ci + a] = w.data[(a * 8 + t) * co + c];
    MPSGraphTensor *weights = constant(data,
        last ? @[ @2, @2, @2, @(co), @(ci) ] : @[ @(ci), @(co), @2, @2, @2 ], (size_t)(ci *co * 8));
    free(data);
    MPSGraphTensor *y =
        [graph convolution3DDataGradientWithIncomingGradientTensor:x
                                                     weightsTensor:weights
                                                       outputShape:dims((int)co, 2 * d)
                                      forwardConvolutionDescriptor:descriptor(2, 0)
                                                              name:nil];
    return [graph additionWithPrimaryTensor:y secondaryTensor:channels(&bias) name:nil];
}

static MPSGraphCompilationDescriptor *compilation(void) {
    MPSGraphCompilationDescriptor *c = [MPSGraphCompilationDescriptor new];
    c.optimizationLevel = MPSGraphOptimizationLevel1;
    return c;
}

static int apple_open(const M7Net *n, int fp32) {
    (void)fp32;
    const char *layout = getenv("M7PLUS_LAYOUT");
    last = !layout || strcmp(layout, "ncdhw") != 0;
    net = n;
    side = n->patch;
    device = MTLCreateSystemDefaultDevice();
    if (!device)
        return -1;
    queue = [device newCommandQueue];
    graph = [MPSGraph new];
    const int P = side;
    placeholder = [graph placeholderWithShape:dims(1, P) dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *x = norm(conv(placeholder, n->stem_conv, 1), n->stem_norm, 1);
    MPSGraphTensor *skips[M7_MAX_STAGES];
    int d = P, cin = n->channels[0];
    for (int s = 0; s < n->stages; s++) {
        for (int b = 0; b < n->blocks[s]; b++) {
            x = block(x, &n->block[s][b], cin, d);
            if (n->block[s][b].stride == 2)
                d /= 2;
            cin = n->channels[s];
        }
        skips[s] = x;
    }
    for (int k = 0; k < n->decoders; k++) {
        x = upsample(x, n->decoder[k].up, d);
        d *= 2;
        x = [graph concatTensor:x
                     withTensor:skips[n->stages - 2 - k]
                      dimension:last ? 4 : 1
                           name:nil];
        x = norm(conv(x, n->decoder[k].conv, 1), n->decoder[k].norm, 1);
    }
    M7Tensor head = m7_tensor(n, n->head), head_bias = m7_bias_of(n, n->head);
    float *hw = last ? NULL : m7_head_oidhw(&head);
    MPSGraphTensor *weights = constant(last ? head.data : hw,
        last ? @[ @1, @1, @1, @(head.shape[0]), @(head.shape[1]) ]
             : @[ @(head.shape[1]), @(head.shape[0]), @1, @1, @1 ],
        (size_t)(head.shape[0] *head.shape[1]));
    free(hw);
    x = [graph convolution3DWithSourceTensor:x
                               weightsTensor:weights
                                  descriptor:descriptor(1, 0)
                                        name:nil];
    result = [graph additionWithPrimaryTensor:x secondaryTensor:channels(&head_bias) name:nil];
    if (last)
        result = [graph transposeTensor:result permutation:@[ @0, @4, @1, @2, @3 ] name:nil];
    MPSGraphShapedType *type = [[MPSGraphShapedType alloc] initWithShape:dims(1, P)
                                                                dataType:MPSDataTypeFloat32];
    executable = [graph compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:device]
                                    feeds:@{placeholder : type}
                            targetTensors:@[ result ]
                         targetOperations:nil
                    compilationDescriptor:compilation()];
    size_t cube = (size_t)P * P * P;
    in_buffer = [device newBufferWithLength:cube * sizeof(float)
                                    options:MTLResourceStorageModeShared];
    out_buffer = [device newBufferWithLength:2 * cube * sizeof(float)
                                     options:MTLResourceStorageModeShared];
    return executable && in_buffer && out_buffer ? 0 : -1;
}

static int apple_forward(const float *input, float *logits) {
    @autoreleasepool {
        const int P = side;
        size_t cube = (size_t)P * P * P;
        memcpy(in_buffer.contents, input, cube * sizeof(float));
        MPSGraphTensorData *in = [[MPSGraphTensorData alloc] initWithMTLBuffer:in_buffer
                                                                         shape:dims(1, P)
                                                                      dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *out =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:out_buffer
                                                    shape:@[ @1, @2, @(P), @(P), @(P) ]
                                                 dataType:MPSDataTypeFloat32];
        [executable runWithMTLCommandQueue:queue
                               inputsArray:@[ in ]
                              resultsArray:@[ out ]
                       executionDescriptor:nil];
        memcpy(logits, out_buffer.contents, 2 * cube * sizeof(float));
    }
    return 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        static const M7Lane lane = {"metal", apple_open, apple_forward};
        return m7_main(argc, argv, &lane);
    }
}
