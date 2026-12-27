#include "cudnn_ops.hpp"
#include <array>
namespace fs {
using D = Plan::D;
using Attr = cudnnBackendAttributeName_t;
using Type = cudnnBackendAttributeType_t;
constexpr auto desc = CUDNN_TYPE_BACKEND_DESCRIPTOR;
D Plan::make(cudnnBackendDescriptorType_t type) {
  D d;
  dn(cudnnBackendCreateDescriptor(type, &d));
  owned.emplace_back(d);
  return d;
}
template <class T> static void set(D d, Attr key, Type type, T value) {
  dn(cudnnBackendSetAttribute(d, key, type, 1, &value));
}
template <class T> static void many(D d, Attr key, Type type, const T &v) {
  dn(cudnnBackendSetAttribute(d, key, type, v.size(), v.data()));
}
static D done(D d) {
  dn(cudnnBackendFinalize(d));
  return d;
}
std::vector<D> Plan::configs(D g, int mode) {
  D heur = make(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
  set(heur, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, desc, g);
  set(heur, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, cudnnBackendHeurMode_t(mode));
  done(heur);
  int64_t count = 0;
  dn(cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS, desc, 0, &count, nullptr));
  std::vector<D> result;
  for (int64_t i = 0; i < count && i < 16; ++i)
    result.push_back(make(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR));
  if (!result.empty()) {
    dn(cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS, desc, result.size(), &count,
                                result.data()));
    if (size_t(count) < result.size())
      result.resize(count);
  }
  return result;
}
void Plan::finalize(cudnnHandle_t h, D config) {
  plan = make(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
  set(plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, h);
  set(plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, desc, config);
  done(plan);
  int64_t bytes = 0, n = 0;
  dn(cudnnBackendGetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                              CUDNN_TYPE_INT64, 1, &n, &bytes));
  require(n == 1 && bytes >= 0 && size_t(bytes) <= workspace_limit, "workspace limit");
  workspace = bytes;
}
D Plan::graph(cudnnHandle_t handle, const IR &ir, const Op &o, int batch,
              const Arena &a, char *weights) {
  auto &p = *this;
  auto in = ir.tensors[o.x], out = ir.tensors[o.y];
  int mode = p.plan_mode;
  int64_t uid = 0;
  auto tensor = [&](int64_t n, int64_t c, int64_t h, int64_t w, void *ptr, cudnnDataType_t type,
                    int64_t alignment, int64_t pitch = 0) {
    if (!pitch)
      pitch = c;
    D d = p.make(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    set(d, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, type);
    set(d, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, ++uid);
    set(d, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, alignment);
    many(d, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, std::array{n, c, h, w});
    many(d, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64,
         std::array{pitch * h * w, int64_t(1), pitch * w, pitch});
    if (!ptr)
      set(d, CUDNN_ATTR_TENSOR_IS_VIRTUAL, CUDNN_TYPE_BOOLEAN, true);
    else {
      p.ids.push_back(uid);
      p.ptrs.push_back(ptr);
    }
    return done(d);
  };
  auto result = [&](bool final) {
    return tensor(batch, out.c, out.h, out.w, final ? a[o.y] : nullptr,
                  final || half ? CUDNN_DATA_HALF : CUDNN_DATA_FLOAT, 16,
                  final ? a.stride(o.y) : out.c);
  };
  int align = in.c == 3 ? 2 : 16;
  D x = tensor(batch, in.c, in.h, in.w, a[o.x], CUDNN_DATA_HALF, align, a.stride(o.x));
  D w = tensor(out.c, in.c, o.k, o.k, weights + o.weight, CUDNN_DATA_HALF, align);
  D prev = result(mode == 3);
  D conv = p.make(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR);
  set(conv, CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE,
      half ? CUDNN_DATA_HALF : CUDNN_DATA_FLOAT);
  set(conv, CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, CUDNN_CROSS_CORRELATION);
  set(conv, CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, CUDNN_TYPE_INT64, int64_t(2));
  auto pair = [&](Attr key, int64_t v) { many(conv, key, CUDNN_TYPE_INT64, std::array{v, v}); };
  pair(CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, o.pad);
  pair(CUDNN_ATTR_CONVOLUTION_POST_PADDINGS, o.pad);
  pair(CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, o.stride);
  pair(CUDNN_ATTR_CONVOLUTION_DILATIONS, 1);
  done(conv);
  D op = p.make(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR);
  set(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC, desc, conv);
  set(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X, desc, x);
  set(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W, desc, w);
  set(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y, desc, prev);
  set(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA, CUDNN_TYPE_FLOAT, 1.f);
  set(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA, CUDNN_TYPE_FLOAT, 0.f);
  std::vector<D> ops{done(op)};
  auto point = [&](cudnnPointwiseMode_t fun, D other, bool final) {
    D pw = p.make(CUDNN_BACKEND_POINTWISE_DESCRIPTOR);
    set(pw, CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, fun);
    set(pw, CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_TYPE_DATA_TYPE, CUDNN_DATA_FLOAT);
    if (fun == CUDNN_POINTWISE_SWISH_FWD)
      set(pw, CUDNN_ATTR_POINTWISE_SWISH_BETA, CUDNN_TYPE_DOUBLE, 1.);
    D d = p.make(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR);
    set(d, CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR, desc, done(pw));
    set(d, CUDNN_ATTR_OPERATION_POINTWISE_XDESC, desc, prev);
    if (other)
      set(d, CUDNN_ATTR_OPERATION_POINTWISE_BDESC, desc, other);
    prev = result(final);
    set(d, CUDNN_ATTR_OPERATION_POINTWISE_YDESC, desc, prev);
    set(d, CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1, CUDNN_TYPE_FLOAT, 1.f);
    set(d, CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2, CUDNN_TYPE_FLOAT, 1.f);
    ops.push_back(done(d));
  };
  if (mode != 3) {
    D bias = tensor(1, out.c, 1, 1, weights + o.bias, CUDNN_DATA_FLOAT, 16);
    point(CUDNN_POINTWISE_ADD, bias, mode == 2 || (!o.silu && o.add < 0));
    if (mode < 2) {
      if (o.silu) {
        if (mode == 0)
          point(CUDNN_POINTWISE_SWISH_FWD, nullptr, o.add < 0);
        else {
          D z = prev;
          point(CUDNN_POINTWISE_SIGMOID_FWD, nullptr, false);
          point(CUDNN_POINTWISE_MUL, z, o.add < 0);
        }
      }
      if (o.add >= 0)
        point(CUDNN_POINTWISE_ADD,
              tensor(batch, out.c, out.h, out.w, a[o.add], CUDNN_DATA_HALF, 16, a.stride(o.add)), true);
    }
  }
  D g = p.make(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
  set(g, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, handle);
  many(g, CUDNN_ATTR_OPERATIONGRAPH_OPS, desc, ops);
  return done(g);
}
void Plan::bind(void *workspace_ptr) {
  if (!plan)
    return;
  pack = make(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
  many(pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, ids);
  many(pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, ptrs);
  set(pack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, workspace_ptr);
  done(pack);
}
} // namespace fs
