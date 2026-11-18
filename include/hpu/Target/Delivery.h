#ifndef HPU_TARGET_DELIVERY_H
#define HPU_TARGET_DELIVERY_H

#include "hpu/Target/Kernel.h"

#include <array>
#include <optional>

namespace hpu::target {

/// Independent modified-SEAL results in mathematical NTT order. The input
/// digest covers the adapter's own inputs. Level IDs are ordered from L=1 up.
struct CkksReference {
  std::string inputSha256;
  unsigned degree = 0;
  std::vector<int64_t> moduli;
  std::vector<int64_t> roots;
  std::vector<int64_t> digitSizes;
  std::vector<std::array<uint64_t, 4>> levelIds;
  std::vector<poly::CkksSnapshot> nodes;
};

std::string inputSha256(const KernelData &inputs);

/// Read a versioned adapter manifest and its limb-major u32le component files.
llvm::Expected<CkksReference> readCkksReference(llvm::StringRef path);

class V1Verification {
public:
  uint64_t nodeWords() const { return comparedNodeWords; }
  uint64_t outputWords() const { return comparedOutputWords; }

private:
  V1Verification() = default;

  struct Golden {
    size_t binding;
    size_t operation;
    unsigned component;
    std::vector<uint32_t> words;
  };

  std::string artifactHash, inputHash, imageHash;
  uint64_t comparedNodeWords = 0, comparedOutputWords = 0;
  std::vector<Golden> golden;
  std::vector<std::optional<size_t>> dmaOperations;
  llvm::json::Object parameters, graph, report;

  friend llvm::Expected<V1Verification>
  verifyForPackageV1(const CompiledKernel &, const BoundKernel &,
                     const CkksReference &);
  friend llvm::Error writePackageV1(const CompiledKernel &, const BoundKernel &,
                                    const V1Verification &, llvm::StringRef,
                                    llvm::StringRef);
};

/// Verify every live scheme node and compare raw DDR output to the oracle.
llvm::Expected<V1Verification>
verifyForPackageV1(const CompiledKernel &kernel, const BoundKernel &bound,
                   const CkksReference &reference);

/// Run the V1 validator against a staging directory before publishing it.
llvm::Error writePackageV1(const CompiledKernel &kernel,
                           const BoundKernel &bound,
                           const V1Verification &verification,
                           llvm::StringRef destination,
                           llvm::StringRef validator);

} // namespace hpu::target

#endif
