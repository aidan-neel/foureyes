#include "ir.hpp"
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
namespace fs {
namespace {
struct Json {
  std::map<std::string, Json> fields;
  std::vector<Json> list;
  std::string value;
  const Json &operator[](const char *key) const { return fields.at(key); }
  int integer() const {
    int n;
    auto end = value.data() + value.size();
    auto r = std::from_chars(value.data(), end, n);
    require(r.ec == std::errc{} && r.ptr == end && n >= 0, "invalid IR integer");
    return n;
  }
  int i(const char *key) const { return (*this)[key].integer(); }
  std::vector<int> ids(const char *key) const {
    std::vector<int> v;
    for (auto &e : (*this)[key].list)
      v.push_back(e.integer());
    return v;
  }
};
struct Parser {
  std::string_view s;
  char peek() {
    s.remove_prefix(std::min(s.size(), s.find_first_not_of(" \r\n\t")));
    return s.empty() ? 0 : s.front();
  }
  bool take(char c) {
    if (peek() != c)
      return false;
    s.remove_prefix(1);
    return true;
  }
  std::string str() {
    require(take('"'), "expected string");
    std::string out;
    while (!s.empty()) {
      char c = s.front();
      s.remove_prefix(1);
      if (c == '"')
        return out;
      if (c == '\\') {
        require(!s.empty() && std::string_view("\"/\\").find(s.front()) != s.npos,
                "unsupported escape");
        c = s.front();
        s.remove_prefix(1);
      }
      out += c;
    }
    throw std::runtime_error("unterminated string");
  }
  Json parse(int depth = 0) {
    require(depth < 16, "IR nesting");
    Json j;
    if (take('{')) {
      if (!take('}')) {
        do {
          auto key = str();
          require(take(':'), "expected colon");
          require(j.fields.emplace(key, parse(depth + 1)).second, "duplicate key");
        } while (take(','));
        require(take('}'), "expected object end");
      }
    } else if (take('[')) {
      if (!take(']')) {
        do {
          j.list.push_back(parse(depth + 1));
        } while (take(','));
        require(take(']'), "expected array end");
      }
    } else if (peek() == '"')
      j.value = str();
    else {
      auto n = s.find_first_of(" \t\r\n,]}");
      require(n && n != s.npos, "invalid scalar");
      j.value = s.substr(0, n);
      s.remove_prefix(n);
    }
    return j;
  }
};
} // namespace
IR::IR(const char *path) {
  require(path && std::filesystem::file_size(path) < 1000000, "invalid IR path or size");
  std::ifstream file(path);
  std::string src((std::istreambuf_iterator<char>(file)), {});
  Parser parser{src};
  auto root = parser.parse();
  output_tensor = root.i("output_tensor");
  const int n_ops = int(root["ops"].list.size());
  const int n_tensors = int(root["tensors"].list.size());
  require(!parser.peek() && root["model"].value == "yolo11s" && root.i("img_size") == 640 &&
              root.i("input_tensor") == 0 && output_tensor == n_tensors - 1 &&
              n_ops > 0 && n_tensors > 1,
          "unsupported IR");
  auto bin = std::filesystem::path(root["weights_file"].value);
  if (bin.is_relative() || !exists(bin))
    bin = std::filesystem::path(path).parent_path() / bin.filename();
  size_t fsz = file_size(bin);
  require(size_t(root.i("weights_bytes")) == fsz && fsz > 0, "weights size mismatch");
  blob.resize(fsz);
  require(bool(std::ifstream(bin, std::ios::binary).read(blob.data(), blob.size())),
          "weights read failed");
  for (auto &j : root["tensors"].list) {
    Tensor t{j.i("h"), j.i("w"), j.i("c"), j.i("last_use_op"), j["dtype"].value == "fp32" ? 4 : 2};
    require(j.i("id") == int(tensors.size()) && t.h > 0 && t.h <= 640 && t.w > 0 && t.w <= 8400 &&
                t.c > 0 && t.c <= 1024 && t.bytes(16) <= 512ULL * 1024 * 1024 && t.last < n_ops &&
                j["dtype"].value == (int(tensors.size()) == output_tensor ? "fp32" : "fp16"),
            "bad tensor");
    tensors.push_back(t);
  }
  int next = 1;
  auto shape = [&](int id, int h, int w, int c) {
    auto &t = tensors.at(id);
    require(t.h == h && t.w == w && t.c == c, "shape mismatch");
  };
  shape(0, 640, 640, 3);
  for (auto &j : root["ops"].list) {
    Op o;
    o.kind = j["op"].value;
    o.name = j["name"].value;
    int index = ops.size();
    require(j.i("id") == index, "bad op order");
    auto input = [&](int id) -> Tensor {
      require(id < next && tensors.at(id).last >= index, "bad lifetime " + o.name);
      return tensors[id];
    };
    auto offsets = [&](std::string p, int count, int channels) {
      o.weight = j.i((p + "w_fp16_off").c_str());
      o.bias = j.i((p + "b_fp32_off").c_str());
      require(o.weight % 16 == 0 && o.bias % 16 == 0 && o.weight + 2 * count <= blob.size() &&
                  o.bias + 4 * channels <= blob.size(),
              "bad weights");
    };
    auto k = o.kind;
    o.y = j.i(k == "split2" ? "out0" : "out");
    require(o.y == next && (o.y == output_tensor) == (k == "detect_decode"), "invalid destination");
    if (k == "detect_decode") {
      o.ins = j.ids("box_ins");
      auto cls = j.ids("cls_ins");
      require(o.ins.size() == 3 && cls.size() == 3 &&
                  j.ids("grids") == std::vector<int>{80, 40, 20} &&
                  j.ids("strides") == std::vector<int>{8, 16, 32} && j.i("nc") == 80 &&
                  j.i("reg_max") == 16,
              "decode parameters");
      o.ins.insert(o.ins.end(), cls.begin(), cls.end());
      for (int i = 0; i < 6; i++) {
        int g = 80 >> (i % 3);
        input(o.ins[i]);
        shape(o.ins[i], g, g, i < 3 ? 64 : 80);
      }
      shape(o.y, 1, 8400, 84);
    } else if (k == "concat") {
      o.ins = j.ids("ins");
      require(o.ins.size() == 2 || o.ins.size() == 3, "concat count");
      auto a = input(o.ins.front());
      int sum = 0;
      for (int id : o.ins) {
        auto b = input(id);
        shape(id, a.h, a.w, b.c);
        sum += b.c;
      }
      shape(o.y, a.h, a.w, sum);
    } else if (k == "up2x_add_silu") {
      o.ins = j.ids("ins");
      require(o.ins.size() == 2, "up2x_add_silu ins");
      auto hi = input(o.ins[0]);
      auto lo = input(o.ins[1]);
      require(hi.c == lo.c && hi.h == lo.h * 2 && hi.w == lo.w * 2, "up2x_add_silu shape");
      shape(o.y, hi.h, hi.w, hi.c);
    } else {
      o.x = j.i(k == "c2psa_attn" ? "qkv_in" : "in");
      auto a = input(o.x);
      if (k == "conv" || k == "dwconv") {
        o.k = j.i("k");
        o.stride = j.i("stride");
        o.pad = j.i("pad");
        int c = j.i("cout");
        bool dw = k == "dwconv";
        o.silu = j["act"].value == "silu";
        require((o.silu || j["act"].value == "none") && (o.k == 1 || o.k == 3) &&
                    (o.stride == 1 || o.stride == 2) && o.pad == o.k / 2 && c <= 1024 &&
                    j.i("cin") == a.c && j.i("groups") == (dw ? a.c : 1),
                "bad convolution");
        shape(o.y, (a.h - 1) / o.stride + 1, (a.w - 1) / o.stride + 1, c);
        if (j["add_in"].value != "null") {
          o.add = j.i("add_in");
          input(o.add);
          auto b = tensors[o.y];
          shape(o.add, b.h, b.w, c);
        }
        require(!dw || (a.c == c && c % 2 == 0 && o.k == 3 && o.stride == 1 && o.silu && o.add < 0),
                "bad depthwise");
        offsets("", o.k * o.k * c * (dw ? 1 : a.c), c);
      } else if (k == "split2") {
        o.other = j.i("out1");
        require(o.other == next + 1 && j.i("c0") <= a.c, "bad split");
        shape(o.y, a.h, a.w, j.i("c0"));
        shape(o.other, a.h, a.w, a.c - j.i("c0"));
      } else if (k == "slice_hi") {
        o.c0 = j.i("c0");
        int c1 = j.i("c1");
        require(o.c0 >= 0 && o.c0 + c1 <= a.c, "bad slice_hi");
        shape(o.y, a.h, a.w, c1);
      } else if (k == "upsample2x")
        shape(o.y, a.h * 2, a.w * 2, a.c);
      else if (k == "sppf_pool") {
        require(j.i("k") == 5 && j.i("n") == 3, "bad pool");
        shape(o.x, 20, 20, 256);
        shape(o.y, 20, 20, 1024);
      } else if (k == "c2psa_attn") {
        require(j.i("num_heads") == 4 && j.i("head_dim") == 64 && j.i("key_dim") == 32 &&
                    std::abs(std::stod(j["scale"].value) - std::sqrt(1. / 32)) < 1e-9,
                "bad attention");
        shape(o.x, 20, 20, 512);
        shape(o.y, 20, 20, 256);
        offsets("pe_", 256 * 9, 256);
      } else
        throw std::runtime_error("unknown op " + k);
    }
    next += 1 + (o.other >= 0);
    ops.push_back(o);
  }
  require(next == n_tensors, "incomplete IR");
}
} // namespace fs
