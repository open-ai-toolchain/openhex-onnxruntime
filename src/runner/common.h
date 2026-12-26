#pragma once
#include <cstddef>
#include <string>
#include <vector>

namespace openhex_runner {

struct Options {
  std::string model;
  std::string ep = "cpu";
  std::string input_shape;  // comma-separated, e.g. 1,3,224,224
  int warmup = 20;
  int runs = 200;
  int intra_op_threads = 1;
  std::string output_json;
  std::string dump_output;
};

Options ParseArgs(int argc, char** argv);
std::vector<int64_t> ParseShape(const std::string& s);
std::vector<float> MakeDeterministicInput(const std::vector<int64_t>& shape);

}  // namespace openhex_runner
