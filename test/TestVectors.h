#ifndef HPU_TEST_VECTORS_H
#define HPU_TEST_VECTORS_H

#include "hpu/Target/Kernel.h"
#include "llvm/Support/Endian.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace hpu::test {

inline void writeWords(const std::filesystem::path &path,
                       llvm::ArrayRef<uint32_t> words) {
  std::ofstream file(path, std::ios::binary);
  for (uint32_t word : words) {
    char bytes[4];
    llvm::support::endian::write32le(bytes, word);
    file.write(bytes, sizeof(bytes));
  }
  file.close();
  if (!file)
    throw std::runtime_error("could not write " + path.string());
}

inline std::filesystem::path writeInputs(const std::filesystem::path &directory,
                                         const target::KernelData &inputs,
                                         const target::Executable &exe) {
  if (!std::filesystem::create_directory(directory))
    throw std::runtime_error("reference output directory must be new");
  auto output = std::filesystem::absolute(directory);
  std::ofstream response(output / "inputs.rsp");
  for (auto [index, binding] : llvm::enumerate(exe.inputs)) {
    auto file = output / ("input_" + std::to_string(index) + ".u32.bin");
    writeWords(file, inputs.find(binding.name)->second);
    response << std::quoted("--input=" + binding.name + "=" + file.string())
             << '\n';
  }
  response.close();
  if (!response)
    throw std::runtime_error("could not write input arguments");
  return output;
}

} // namespace hpu::test

#endif
