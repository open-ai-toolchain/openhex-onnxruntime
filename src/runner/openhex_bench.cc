#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "runner/common.h"

namespace {

using Clock = std::chrono::steady_clock;

void ConfigureEp(Ort::SessionOptions& session_options, const std::string& ep) {
  if (ep == "cpu") return;
  std::unordered_map<std::string, std::string> opts;
  if (ep == "openhex") {
    const char* env = std::getenv("OPENHEX_PROVIDER_OPTIONS");
    if (env) opts["priority"] = env;  // e.g. "high" (reserved in v0.1)
  } else if (ep == "qnn") {
    // ORT QNN EP requires backend_path (e.g. libQnnHtp.so); pass via env.
    if (const char* v = std::getenv("QNN_BACKEND_PATH")) opts["backend_path"] = v;
    if (const char* v = std::getenv("QNN_HTP_ARCH")) opts["htp_arch"] = v;
    if (const char* v = std::getenv("QNN_SOC_MODEL")) opts["soc_model"] = v;
    if (const char* v = std::getenv("QNN_PROFILING_LEVEL")) opts["profiling_level"] = v;
  }
  try {
    session_options.AppendExecutionProvider(openhex_runner::ProviderName(ep), opts);
  } catch (const Ort::Exception& e) {
    throw std::runtime_error("Failed to enable EP '" + ep + "': " + e.what());
  }
}

double Percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  double idx = (v.size() - 1) * p / 100.0;
  std::size_t lo = static_cast<std::size_t>(std::floor(idx));
  std::size_t hi = static_cast<std::size_t>(std::ceil(idx));
  return v[lo] + (v[hi] - v[lo]) * (idx - lo);
}

void WriteJson(const std::string& path, const std::string& content) {
  if (path.empty()) return;
  std::ofstream f(path);
  f << content;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    auto opt = openhex_runner::ParseArgs(argc, argv);
    OrtLoggingLevel ort_log_level = ORT_LOGGING_LEVEL_WARNING;
    if (const char* lvl = std::getenv("OPENHEX_ORT_LOG_LEVEL")) {
      std::string s(lvl);
      if (s == "verbose") ort_log_level = ORT_LOGGING_LEVEL_VERBOSE;
      else if (s == "info") ort_log_level = ORT_LOGGING_LEVEL_INFO;
      else if (s == "error") ort_log_level = ORT_LOGGING_LEVEL_ERROR;
    }
    Ort::Env env(ort_log_level, "openhex_bench");
    Ort::SessionOptions so;
    so.SetIntraOpNumThreads(opt.intra_op_threads);
    ConfigureEp(so, opt.ep);

    auto t_load0 = Clock::now();
    Ort::Session session(env, opt.model.c_str(), so);
    double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_load0).count();

    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name = session.GetInputNameAllocated(0, allocator);
    auto output_name = session.GetOutputNameAllocated(0, allocator);
    auto input_type = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
    auto input_dims = input_type.GetShape();
    if (!opt.input_shape.empty()) input_dims = openhex_runner::ParseShape(opt.input_shape);

    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<float> input_data_f;
    std::vector<uint8_t> input_data_u8;
    Ort::Value input_tensor{nullptr};
    if (input_type.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
      input_data_u8 = openhex_runner::MakeDeterministicInputU8(input_dims);
      input_tensor = Ort::Value::CreateTensor<uint8_t>(
          mem_info, input_data_u8.data(), input_data_u8.size(), input_dims.data(), input_dims.size());
    } else {
      input_data_f = openhex_runner::MakeDeterministicInput(input_dims);
      input_tensor = Ort::Value::CreateTensor<float>(
          mem_info, input_data_f.data(), input_data_f.size(), input_dims.data(), input_dims.size());
    }

    const char* input_names[] = {input_name.get()};
    const char* output_names[] = {output_name.get()};

    // Warmup
    for (int i = 0; i < opt.warmup; ++i) {
      auto outs = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
      if (outs.empty()) throw std::runtime_error("empty outputs");
    }

    // Measured runs
    std::vector<double> latencies_ms;
    std::vector<float> last_output;
    for (int i = 0; i < opt.runs; ++i) {
      auto t0 = Clock::now();
      auto outs = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
      double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      latencies_ms.push_back(ms);
      if (i == opt.runs - 1) {
        auto info = outs[0].GetTensorTypeAndShapeInfo();
        auto* p = outs[0].GetTensorData<float>();
        last_output.assign(p, p + info.GetElementCount());
      }
    }

    double sum = std::accumulate(latencies_ms.begin(), latencies_ms.end(), 0.0);
    double mean = sum / latencies_ms.size();
    std::string json = "{\n";
    json += "  \"ep\": \"" + opt.ep + "\",\n";
    json += "  \"model\": \"" + opt.model + "\",\n";
    json += "  \"warmup_runs\": " + std::to_string(opt.warmup) + ",\n";
    json += "  \"measured_runs\": " + std::to_string(opt.runs) + ",\n";
    json += "  \"load_ms\": " + std::to_string(load_ms) + ",\n";
    json += "  \"latency_p50_ms\": " + std::to_string(Percentile(latencies_ms, 50.0)) + ",\n";
    json += "  \"latency_p90_ms\": " + std::to_string(Percentile(latencies_ms, 90.0)) + ",\n";
    json += "  \"latency_p95_ms\": " + std::to_string(Percentile(latencies_ms, 95.0)) + ",\n";
    json += "  \"latency_p99_ms\": " + std::to_string(Percentile(latencies_ms, 99.0)) + ",\n";
    json += "  \"latency_mean_ms\": " + std::to_string(mean) + ",\n";
    json += "  \"throughput_fps\": " + std::to_string(1000.0 / mean) + "\n";
    json += "}\n";
    WriteJson(opt.output_json, json);
    std::printf("%s", json.c_str());

    if (!opt.dump_output.empty()) {
      std::ofstream f(opt.dump_output, std::ios::binary);
      f.write(reinterpret_cast<const char*>(last_output.data()),
              static_cast<std::streamsize>(last_output.size() * sizeof(float)));
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[openhex_bench] ERROR: %s\n", e.what());
    return 1;
  }
}
