#include "runner/common.h"
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <stdexcept>

namespace openhex_runner {

Options ParseArgs(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model") opt.model = next();
    else if (a == "--ep") opt.ep = next();
    else if (a == "--input-shape") opt.input_shape = next();
    else if (a == "--input-file") opt.input_file = next();
    else if (a == "--input-count") opt.input_count = std::stoi(next());
    else if (a == "--dump-all-outputs") opt.dump_all_outputs = next();
    else if (a == "--warmup") opt.warmup = std::stoi(next());
    else if (a == "--runs") opt.runs = std::stoi(next());
    else if (a == "--threads") opt.intra_op_threads = std::stoi(next());
    else if (a == "--output-json") opt.output_json = next();
    else if (a == "--dump-output") opt.dump_output = next();
    else if (a == "--help" || a == "-h") {
      std::printf(
          "Usage: %s --model <file.onnx> [--ep cpu|qnn|openhex] [--input-shape 1,3,224,224] "
          "[--input-file raw.bin] [--input-count N] [--dump-all-outputs all.bin] "
          "[--warmup 20] [--runs 200] [--threads 1] [--output-json out.json]\n", argv[0]);
      std::exit(0);
    } else {
      throw std::runtime_error("unknown arg: " + a);
    }
  }
  if (opt.model.empty()) throw std::runtime_error("--model is required");
  if (opt.warmup < 0 || opt.runs <= 0) throw std::runtime_error("invalid warmup/runs");
  if (opt.input_count <= 0) throw std::runtime_error("invalid input_count");
  return opt;
}

std::vector<int64_t> ParseShape(const std::string& s) {
  std::vector<int64_t> shape;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (!tok.empty()) shape.push_back(std::stoll(tok));
  }
  return shape;
}

std::string ProviderName(const std::string& ep) {
  if (ep == "qnn") return "QNN";
  if (ep == "openhex") return "OpenHex";
  return ep;
}

std::vector<float> MakeDeterministicInput(const std::vector<int64_t>& shape) {
  std::size_t count = 1;
  for (auto d : shape) count *= static_cast<std::size_t>(d);
  std::vector<float> data(count);
  for (std::size_t i = 0; i < count; ++i) {
    // Deterministic [0,1) pseudo-random sequence; identical across backends.
    data[i] = static_cast<float>((i * 1103515245u + 12345u) & 0x7fffffffu) / 2147483648.0f;
  }
  return data;
}

std::vector<uint8_t> MakeDeterministicInputU8(const std::vector<int64_t>& shape) {
  std::size_t count = 1;
  for (auto d : shape) count *= static_cast<std::size_t>(d);
  std::vector<uint8_t> data(count);
  for (std::size_t i = 0; i < count; ++i) {
    // Deterministic 0..255 sequence; identical across backends (e.g. SSD uint8 input).
    data[i] = static_cast<uint8_t>(((i * 1103515245u + 12345u) >> 16) & 0xffu);
  }
  return data;
}

}  // namespace openhex_runner
