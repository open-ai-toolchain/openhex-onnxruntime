// Single-inference runner with output dump (used as golden dumper for accuracy_check.py).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

#include <onnxruntime_cxx_api.h>

#include "runner/common.h"

int main(int argc, char** argv) {
  try {
    auto opt = openhex_runner::ParseArgs(argc, argv);
    opt.runs = 1;
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "openhex_run");
    Ort::SessionOptions so;
    so.SetIntraOpNumThreads(opt.intra_op_threads);
    if (opt.ep != "cpu") so.AppendExecutionProvider(openhex_runner::ProviderName(opt.ep), {});

    Ort::Session session(env, opt.model.c_str(), so);
    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name = session.GetInputNameAllocated(0, allocator);
    auto output_name = session.GetOutputNameAllocated(0, allocator);
    auto input_dims = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (!opt.input_shape.empty()) input_dims = openhex_runner::ParseShape(opt.input_shape);

    auto input_data = openhex_runner::MakeDeterministicInput(input_dims);
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info, input_data.data(), input_data.size(), input_dims.data(), input_dims.size());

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
