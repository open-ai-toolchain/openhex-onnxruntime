#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace openhex_runner {

struct Options {
  std::string model;
  std::string ep = "cpu";
  std::string input_shape;  // comma-separated, e.g. 1,3,224,224
  std::string input_file;   // optional raw float32/uint8 binary input
  int input_count = 1;      // number of consecutive inputs in --input-file
  std::string dump_all_outputs;  // optional raw float32 output of every measured run
  int warmup = 20;
  int runs = 200;
  int intra_op_threads = 1;
  std::string output_json;
  std::string dump_output;
};

Options ParseArgs(int argc, char** argv);
std::vector<int64_t> ParseShape(const std::string& s);
std::vector<float> MakeDeterministicInput(const std::vector<int64_t>& shape);
std::vector<uint8_t> MakeDeterministicInputU8(const std::vector<int64_t>& shape);
// Map CLI aliases to ORT provider names: qnn -> "QNN", openhex -> "OpenHex".
std::string ProviderName(const std::string& ep);

}  // namespace openhex_runner
