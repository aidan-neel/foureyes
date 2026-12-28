#include "engine.hpp"
#include "ir_loader.hpp"
#include <cmath>
#include <numeric>

namespace {
using T = MPSGraphTensor *;
constexpr auto halfType = MPSDataTypeFloat16, full = MPSDataTypeFloat32;
struct Builder {
  const MetalIR &ir;
  int b;
  bool last;
  const std::array<uint8_t, 121> &mask;
  MPSGraph *g = [MPSGraph new];
  MPSGraphTensorNamedDataLayout layout =
      last ? MPSGraphTensorNamedDataLayoutNHWC
           : MPSGraphTensorNamedDataLayoutNCHW;
  int axis = last ? 3 : 1;
  std::array<T, 121> t{};
  MPSShape *shape(int n, int c, int h, int w) {
    return last ? @[ @(n), @(h), @(w), @(c) ] : @[ @(n), @(c), @(h), @(w) ];
  }
  T constant(const void *data, size_t bytes, MPSShape *s,
             MPSDataType type = full) {
    return [g constantWithData:[NSData dataWithBytes:data length:bytes]
                         shape:s
                      dataType:type];
  }
  T reshape(T x, MPSShape *s) {
    return [g reshapeTensor:x withShape:s name:nil];
  }
  T fp32(T x) { return [g castTensor:x toType:full name:nil]; }
  T add(T x, T y) {
    return [g additionWithPrimaryTensor:x secondaryTensor:y name:nil];
  }
  T sub(T x, T y) {
    return [g subtractionWithPrimaryTensor:x secondaryTensor:y name:nil];
  }
  T mul(T x, T y) {
    return [g multiplicationWithPrimaryTensor:x secondaryTensor:y name:nil];
  }
  T scale(T x, double s) {
    return mul(x, [g constantWithScalar:s dataType:full]);
  }
  T silu(T x) { return mul(x, [g sigmoidWithTensor:x name:nil]); }
  T slice(T x, int d, int start, int len) {
    return [g sliceTensor:x dimension:d start:start length:len name:nil];
  }
  T transpose(T x) {
    return [g transposeTensor:x dimension:2 withDimension:3 name:nil];
  }
  T nchw(T x) {
    return last ? [g transposeTensor:x permutation:@[ @0, @3, @1, @2 ] name:nil]
                : x;
  }
  T conv(T x, const fs::Op &o, int k, int stride, int ci, int co, int groups) {
    int p = k / 2, depth = ci / groups;
    auto d = [MPSGraphConvolution2DOpDescriptor
        descriptorWithStrideInX:stride
                      strideInY:stride
                dilationRateInX:1
                dilationRateInY:1
                         groups:groups
                    paddingLeft:p
                   paddingRight:p
                     paddingTop:p
                  paddingBottom:p
                   paddingStyle:MPSGraphPaddingStyleExplicit
                     dataLayout:layout
                  weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
    T w = constant(ir.blob.data() + o.weight, 2 * k * k * depth * co,
                   @[ @(co), @(k), @(k), @(depth) ], halfType);
    w = [g transposeTensor:w permutation:@[ @1, @2, @3, @0 ] name:nil];
    T bias = constant(ir.blob.data() + o.bias, 4 * co, shape(1, co, 1, 1));
    bool promote = mask[o.y];
    if (promote) {
      x = fp32(x);
      w = fp32(w);
    }
    T y = [g convolution2DWithSourceTensor:x
                             weightsTensor:w
                                descriptor:d
                                      name:nil];
    if (promote)
      return [g castTensor:add(y, bias) toType:halfType name:nil];
    return add(y, [g castTensor:bias toType:halfType name:nil]);
  }
  T attention(T x, const fs::Op &o) {
    T qkv = reshape(nchw(x), @[ @(b), @4, @128, @400 ]);
    T q = scale(fp32(slice(qkv, 2, 0, 32)), std::sqrt(1. / 32));
    T k = fp32(slice(qkv, 2, 32, 32)), v = slice(qkv, 2, 64, 64);
    T logits = [g matrixMultiplicationWithPrimaryTensor:transpose(q)
                                        secondaryTensor:k
                                                   name:nil];
    T att = [g softMaxWithTensor:logits axis:3 name:nil];
    T y = [g matrixMultiplicationWithPrimaryTensor:fp32(v)
                                   secondaryTensor:transpose(att)
                                              name:nil];
    auto image = [&](T z) {
      T spatial = reshape(z, @[ @(b), @256, @20, @20 ]);
      return last ? [g transposeTensor:spatial
                           permutation:@[ @0, @2, @3, @1 ]
                                  name:nil]
                  : spatial;
    };
    return add(image([g castTensor:y toType:halfType name:nil]),
               conv(image(v), o, 3, 1, 256, 256, 256));
  }
  T decode(const fs::Op &o) {
    auto cat = [&](int start, int channels) {
      NSMutableArray *levels = [NSMutableArray array];
      for (int i = 0; i < 3; i++) {
        int grid = 80 >> i;
        [levels addObject:reshape(nchw(t[o.ins[start + i]]),
                                  @[ @(b), @(channels), @(grid * grid) ])];
      }
      return fp32([g concatTensors:levels dimension:2 name:nil]);
    };
    T logits = reshape(cat(0, 64), @[ @(b), @4, @16, @8400 ]);
    float bins[16];
    std::iota(bins, bins + 16, 0.f);
    T weighted = mul([g softMaxWithTensor:logits axis:2 name:nil],
                     constant(bins, sizeof(bins), @[ @1, @1, @16, @1 ]));
    T dist = reshape([g reductionSumWithTensor:weighted axis:2 name:nil],
                     @[ @(b), @4, @8400 ]);
    std::vector<float> anchors(16800), strides(8400);
    int j = 0;
    for (int grid : {80, 40, 20})
      for (int i = 0; i < grid * grid; i++, j++) {
        anchors[j] = i % grid + .5f;
        anchors[j + 8400] = i / grid + .5f;
        strides[j] = 640 / grid;
      }
    T a = constant(anchors.data(), 16800 * 4, @[ @1, @2, @8400 ]);
    T lo = sub(a, slice(dist, 1, 0, 2)), hi = add(a, slice(dist, 1, 2, 2));
    T boxes = [g concatTensors:@[ scale(add(lo, hi), .5), sub(hi, lo) ]
                     dimension:1
                          name:nil];
    boxes = mul(boxes, constant(strides.data(), 8400 * 4, @[ @1, @1, @8400 ]));
    return
        [g concatTensors:@[ boxes, [g sigmoidWithTensor:cat(3, 80) name:nil] ]
               dimension:1
                    name:nil];
  }
  T build(const fs::Op &o) {
    auto &k = o.kind;
    auto y = ir.tensors[o.y];
    T x = o.x >= 0 ? t[o.x] : nil;
    if (k == "conv" || k == "dwconv") {
      int ci = ir.tensors[o.x].c;
      T z = conv(x, o, o.k, o.stride, ci, y.c, k == "dwconv" ? ci : 1);
      if (o.silu)
        z = silu(z);
      return o.add >= 0 ? add(z, t[o.add]) : z;
    }
    if (k == "split2") {
      t[o.other] = slice(x, axis, y.c, ir.tensors[o.other].c);
      return slice(x, axis, 0, y.c);
    }
    if (k == "slice_hi")
      return slice(x, axis, o.c0, y.c);
    if (k == "up2x_add_silu" || k == "upsample2x") {
      T source = x ?: t[o.ins[1]];
      T up = [g resizeTensor:source
                        size:@[ @(y.h), @(y.w) ]
                        mode:MPSGraphResizeNearest
                centerResult:YES
                alignCorners:NO
                      layout:layout
                        name:nil];
      return x ? up : silu(add(t[o.ins[0]], up));
    }
    if (k == "concat") {
      NSMutableArray *parts = [NSMutableArray array];
      for (int i : o.ins)
        [parts addObject:t[i]];
      return [g concatTensors:parts dimension:axis name:nil];
    }
    if (k == "sppf_pool") {
      auto d = [MPSGraphPooling2DOpDescriptor
          descriptorWithKernelWidth:5
                       kernelHeight:5
                          strideInX:1
                          strideInY:1
                    dilationRateInX:1
                    dilationRateInY:1
                        paddingLeft:2
                       paddingRight:2
                         paddingTop:2
                      paddingBottom:2
                       paddingStyle:MPSGraphPaddingStyleExplicit
                         dataLayout:layout];
      NSMutableArray *parts = [NSMutableArray arrayWithObject:x];
      for (int i = 0; i < 3; i++) {
        x = [g maxPooling2DWithSourceTensor:x descriptor:d name:nil];
        [parts addObject:x];
      }
      return [g concatTensors:parts dimension:axis name:nil];
    }
    if (k == "c2psa_attn")
      return attention(x, o);
    fs::require(k == "detect_decode", "unsupported op");
    return decode(o);
  }
};
} // namespace
void Engine::compile(const char *path, int optimization) {
  MetalIR ir(path);
  weights = ir.blob.size();
  Builder graph{ir, batch, bool(nhwc), promote};
  auto g = graph.g;
  auto s = graph.shape(batch, 3, 640, 640);
  auto x = [g placeholderWithShape:s dataType:halfType name:@"rgb"];
  graph.t[0] = x;
  NSMutableArray *targets = [NSMutableArray array];
  NSMutableArray *data = [NSMutableArray array];
  for (auto &o : ir.ops) {
    if (rawHeads && o.kind == "detect_decode") {
      for (int i = 0; i < 6; ++i) {
        int id = o.ins[i];
        auto tensor = graph.nchw(graph.t[id]);
        heads[i] = allocate(ir.tensors[id].bytes(batch));
        [targets addObject:tensor];
        [data
            addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:heads[i]
                                                              shape:tensor.shape
                                                           dataType:halfType]];
      }
      break;
    }
    graph.t[o.y] = graph.build(o);
  }
  auto target = graph.t[ir.output_tensor];
  if (tap)
    target = graph.nchw(graph.t.at(tap));
  auto type = [[MPSGraphShapedType alloc] initWithShape:s dataType:halfType];
  auto descriptor = [MPSGraphCompilationDescriptor new];
  if (optimization == 1)
    descriptor.optimizationLevel = MPSGraphOptimizationLevel1;
  else if (optimization == 0)
    descriptor.optimizationLevel = MPSGraphOptimizationLevel0;
  program = [g compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:device]
                           feeds:@{x : type}
                   targetTensors:rawHeads ? targets : @[ target ]
                targetOperations:nil
           compilationDescriptor:descriptor];
  fs::require(program, "graph compilation failed");
  program.options = MPSGraphOptionsNone;
  feeds = @[ [[MPSGraphTensorData alloc] initWithMTLBuffer:input
                                                     shape:s
                                                  dataType:halfType] ];
  if (rawHeads) {
    results = data;
    if (!neon)
      candidates = allocate(4 + 512 * sizeof(Box));
    return;
  }
  if (tap) {
    probe = allocate(ir.tensors.at(tap).bytes(batch));
    results = @[ [[MPSGraphTensorData alloc] initWithMTLBuffer:probe
                                                         shape:target.shape
                                                      dataType:halfType] ];
    return;
  }
  results =
      @[ [[MPSGraphTensorData alloc] initWithMTLBuffer:output
                                                 shape:@[ @(batch), @84, @8400 ]
                                              dataType:full] ];
}
