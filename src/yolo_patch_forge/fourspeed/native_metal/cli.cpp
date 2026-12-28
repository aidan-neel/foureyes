#include "api.h"
#include "coreml_api.h"
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mach/mach.h>
#include <mach-o/dyld.h>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/sysctl.h>
#include <vector>

namespace {
using Path = std::filesystem::path;
using Clock = std::chrono::steady_clock;
constexpr const char *classes[] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter",
    "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear",
    "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase",
    "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush"};
static_assert(std::size(classes) == 80);

Path bundle() {
  uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  std::vector<char> path(size);
  if (_NSGetExecutablePath(path.data(), &size))
    throw std::runtime_error("cannot locate executable");
  return std::filesystem::canonical(path.data()).parent_path();
}

struct Image {
  int w, h;
  std::vector<uint8_t> rgb;

  explicit Image(const Path &path) {
    auto url = CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8 *>(path.c_str()), strlen(path.c_str()), false);
    auto source = url ? CGImageSourceCreateWithURL(url, nullptr) : nullptr;
    if (url)
      CFRelease(url);
    auto image = source ? CGImageSourceCreateImageAtIndex(source, 0, nullptr) : nullptr;
    if (source)
      CFRelease(source);
    if (!image)
      throw std::runtime_error("cannot read image: " + path.string());
    std::unique_ptr<CGImage, decltype(&CGImageRelease)> owner(image, CGImageRelease);
    if (CGImageGetWidth(image) > 16384 || CGImageGetHeight(image) > 16384)
      throw std::runtime_error("image exceeds 16384 pixels per side");
    w = CGImageGetWidth(image);
    h = CGImageGetHeight(image);
    rgb.resize(w * h * 4);
    auto space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    auto ctx = CGBitmapContextCreate(rgb.data(), w, h, 8, w * 4, space,
                                     kCGImageAlphaPremultipliedLast);
    CGColorSpaceRelease(space);
    if (!ctx)
      throw std::runtime_error("cannot allocate image context");
    CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), image);
    CGContextRelease(ctx);
    for (int i = 0; i < w * h; ++i)
      for (int j = 0; j < 3; ++j)
        rgb[3 * i + j] = rgb[4 * i + j];
    rgb.resize(w * h * 3);
  }
};

struct Options {
  std::string backend = "both";
  Path image;
  float conf = .25f, iou = .45f;
  bool b8 = false, bench = false, bgr = false;
};

float threshold(const std::string &value) {
  size_t end;
  float x = std::stof(value, &end);
  if (end != value.size() || !(x >= 0 && x <= 1))
    throw std::runtime_error("threshold must be in [0, 1]");
  return x;
}

Options parse(int argc, char **argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    std::string flag = argv[i];
    if (flag == "--b8") {
      opt.b8 = true;
      continue;
    }
    if (flag == "--bench") {
      opt.bench = true;
      continue;
    }
    if (flag == "--bgr") {
      opt.bgr = true;
      continue;
    }
    if (++i == argc || !*argv[i])
      throw std::runtime_error("missing value for " + flag);
    if (flag == "--backend")
      opt.backend = argv[i];
    else if (flag == "--image")
      opt.image = argv[i];
    else if (flag == "--conf")
      opt.conf = threshold(argv[i]);
    else if (flag == "--iou")
      opt.iou = threshold(argv[i]);
    else
      throw std::runtime_error("unknown option: " + flag);
  }
  if (opt.backend != "ane" && opt.backend != "metal" && opt.backend != "both")
    throw std::runtime_error("expected --backend ane|metal|both");
  if (opt.b8 && !opt.image.empty())
    throw std::runtime_error("--b8 requires benchmark mode");
  return opt;
}

struct Detector {
  bool ane;
  std::unique_ptr<void, void (*)(void *)> handle;
  float boxes[300][6]{};

  Detector(bool ane, int batch, const Path &models)
      : ane(ane), handle(nullptr, ane ? fs_coreml_destroy : fs_metal_destroy) {
    if (ane) {
      auto path = models / ("yolo11s_r8_ane_b" + std::to_string(batch) + ".mlmodelc");
      handle.reset(fs_coreml_create(nullptr, path.c_str(), batch, 1, 0));
    } else {
      handle.reset(fs_metal_create(nullptr));
      if (handle) {
        uint8_t promote[121]{};
        for (int id : {43, 56, 72, 95})
          promote[id] = 1;
        check(fs_metal_prepare_ex(handle.get(), (models / "fourspeed_ir_v2.json").c_str(),
                                  batch, 0, 1, 2, promote, 0));
      }
    }
    if (!handle)
      check(-1);
  }

  int check(int status) const {
    if (status < 0)
      throw std::runtime_error(ane ? fs_coreml_last_error() : fs_metal_last_error());
    return status;
  }

  int detect(const Image &im, const Options &opt) {
    double ms[4];
    auto p = handle.get();
    auto detect = ane ? fs_coreml_detect : fs_metal_detect;
    return check(detect(p, im.rgb.data(), im.w, im.h, opt.bgr, opt.conf,
                        opt.iou, 300, boxes[0], ms));
  }
};

double rss() {
  mach_task_basic_info_data_t info{};
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
    throw std::runtime_error("RSS unavailable");
  return info.resident_size / 1e6;
}

template <typename F> double timed(F run) {
  auto start = Clock::now();
  run();
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

template <typename F> void measure(const char *name, int batch, F run) {
  for (int i = 0; i < 20; ++i)
    run();
  std::vector<double> ms(100);
  for (auto &t : ms)
    t = timed(run);
  std::sort(ms.begin(), ms.end());
  double fps = 1000 * batch * ms.size() / std::accumulate(ms.begin(), ms.end(), 0.);
  printf("B%d %s  %.2f FPS  p50 %.3f ms  p95 %.3f ms  RSS %.1f MB\n",
         batch, name, fps, ms[49], ms[94], rss());
}

void run(bool ane, const Path &models, const Image &im, const Options &opt) {
  printf("\nR8 %s\n", ane ? "ANE (Core ML, automatic placement)" : "Pure Metal GPU");
  std::vector<uint16_t> input;
  {
    Detector d(ane, 1, models);
    int count;
    double ms = timed([&] { count = d.detect(im, opt); });
    printf("First %s inference %.3f ms, %d detections\n", opt.bgr ? "BGR" : "RGB", ms, count);
    for (int i = 0; i < count; ++i) {
      auto b = d.boxes[i];
      printf("  %-15s %.4f  [%.1f, %.1f, %.1f, %.1f]\n",
             classes[int(b[5])], b[4], b[0], b[1], b[2], b[3]);
    }
    if (!opt.image.empty() && !opt.bench)
      return;
    auto data = static_cast<uint16_t *>((ane ? fs_coreml_buffer : fs_metal_buffer)(
        d.handle.get(), 0));
    for (int i = 0; i < (opt.b8 ? 8 : 1); ++i)
      input.insert(input.end(), data, data + 3 * 640 * 640);
    auto forward = ane ? fs_coreml_run_fp16 : fs_metal_run_fp16;
    measure("model", 1, [&] { d.check(forward(d.handle.get(), input.data())); });
    measure("E2E", 1, [&] { d.detect(im, opt); });
  }
  if (opt.b8) {
    Detector d(ane, 8, models);
    auto forward = ane ? fs_coreml_run_fp16 : fs_metal_run_fp16;
    measure("model", 8, [&] { d.check(forward(d.handle.get(), input.data())); });
  }
}
} // namespace

int main(int argc, char **argv) try {
  auto opt = parse(argc, argv);
  auto root = bundle();
  auto path = opt.image.empty() ? root / "sample_bus.jpg" : opt.image;
  Image im(path);
  if (opt.bgr)
    for (size_t i = 0; i < im.rgb.size(); i += 3)
      std::swap(im.rgb[i], im.rgb[i + 2]);
  char chip[256] = "Apple Silicon";
  size_t size = sizeof(chip);
  sysctlbyname("machdep.cpu.brand_string", chip, &size, nullptr, 0);
  printf("%s | %s (%dx%d)\n", chip, path.filename().c_str(), im.w, im.h);
  if (opt.backend != "metal")
    run(true, root / "models", im, opt);
  if (opt.backend != "ane")
    run(false, root / "models", im, opt);
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "FourSpeed: %s\n", e.what());
  return 1;
}
