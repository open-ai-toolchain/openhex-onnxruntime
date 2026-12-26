// Single-inference runner with output dump (used as golden dumper for accuracy_check.py).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

#include <onnxruntime_cxx_api.h>

#include "runner/common.h"

int main(int argc, char** argv) {
  try {
    auto opt = openhex_runner::ParseArgs(argc, argv);
    opt.runs = 1;
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "openhex_run");
    Ort::SessionOptions so;
    so.SetIntraOpNumThreads(opt.intra_op_threads);
    if (opt.ep != "cpu") {
      std::unordered_map<std::string, std::string> ep_opts;
      if (opt.ep == "qnn") {
        if (const char* v = std::getenv("QNN_BACKEND_PATH")) ep_opts["backend_path"] = v;
        if (const char* v = std::getenv("QNN_HTP_ARCH")) ep_opts["htp_arch"] = v;
        if (const char* v = std::getenv("QNN_SOC_MODEL")) ep_opts["soc_model"] = v;
      }
      so.AppendExecutionProvider(openhex_runner::ProviderName(opt.ep), ep_opts);
    }

    Ort::Session session(env, opt.model.c_str(), so);
    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name = session.GetInputNameAllocated(0, allocator);
    auto output_name = session.GetOutputNameAllocated(0, allocator);
    auto input_info = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
    auto input_dims = input_info.GetShape();
    if (!opt.input_shape.empty()) input_dims = openhex_runner::ParseShape(opt.input_shape);

    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<float> input_data_f;
    std::vector<uint8_t> input_data_u8;
    Ort::Value input_tensor{nullptr};
    if (input_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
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
    auto outs = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);

    if (!opt.dump_output.empty()) {
      auto info = outs[0].GetTensorTypeAndShapeInfo();
      auto* p = outs[0].GetTensorData<float>();
      std::ofstream f(opt.dump_output, std::ios::binary);
      f.write(reinterpret_cast<const char*>(p),
              static_cast<std::streamsize>(info.GetElementCount() * sizeof(float)));
    }
    std::printf("openhex_run ok: ep=%s model=%s\n", opt.ep.c_str(), opt.model.c_str());
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[openhex_run] ERROR: %s\n", e.what());
    return 1;
  }
}
