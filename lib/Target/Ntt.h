#ifndef HPU_TARGET_NTT_H
#define HPU_TARGET_NTT_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace hpu::target {

inline constexpr unsigned wordsPerLine = 64;
inline constexpr unsigned bytesPerLine = wordsPerLine * sizeof(uint32_t);
inline constexpr unsigned twiddleChains = 8;
inline constexpr unsigned templateLines = 2;
inline constexpr unsigned templateWords = templateLines * wordsPerLine;

struct Ring {
  uint32_t degree;
  uint32_t modulus;
  uint32_t root;
};

enum class FactorKind { Pre, Forward, Inverse, Post };

std::optional<FactorKind> parseFactorKind(llvm::StringRef name);
llvm::StringRef factorKindName(FactorKind kind);

struct NttTemplates {
  using Payload = std::array<uint32_t, templateWords>;
  std::vector<Payload> forward;
  std::vector<Payload> inverse;
  Payload pre;
  Payload post;
};

/// Generate ABI 4 physical tables and check every K=8 reconstructed factor.
llvm::Expected<NttTemplates> makeNttTemplates(Ring ring);

/// Expand the payload as the on-chip factor stream does.
llvm::Expected<std::vector<uint32_t>>
expandFactors(llvm::ArrayRef<uint32_t> payload, uint32_t modulus,
              unsigned batches);

std::vector<uint32_t> runStage(llvm::ArrayRef<uint32_t> input,
                               llvm::ArrayRef<uint32_t> factors,
                               uint32_t modulus, unsigned stage, bool inverse);

/// Layout adapters for the mathematical coefficient/evaluation array order.
std::vector<uint32_t> permuteCoefficients(llvm::ArrayRef<uint32_t> words);
std::vector<uint32_t> packSpectrum(llvm::ArrayRef<uint32_t> natural);
std::vector<uint32_t> unpackSpectrum(llvm::ArrayRef<uint32_t> physical);

uint32_t addResidues(uint32_t a, uint32_t b, uint32_t q);
uint32_t subResidues(uint32_t a, uint32_t b, uint32_t q);
uint32_t mulResidues(uint32_t a, uint32_t b, uint32_t q);
uint64_t barrettMu(uint32_t modulus);

} // namespace hpu::target

#endif
