#ifndef HPU_TARGET_V1_H
#define HPU_TARGET_V1_H

#include "hpu/Target/Kernel.h"

#include <map>
#include <optional>

namespace hpu::target::v1 {

std::string artifactSha256(const CompiledKernel &kernel);
std::string imageSha256(llvm::ArrayRef<uint32_t> image);

using Files = std::map<std::string, std::string>;

llvm::Error renderProgram(const Executable &exe, llvm::StringRef stem,
                          llvm::ArrayRef<std::optional<size_t>> dmaOperations,
                          const llvm::json::Array &operations, Files &files);

} // namespace hpu::target::v1

#endif
