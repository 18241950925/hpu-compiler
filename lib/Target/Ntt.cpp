#include "Ntt.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <limits>
#include <numeric>

using namespace llvm;

namespace hpu::target {

std::optional<FactorKind> parseFactorKind(StringRef name) {
  return StringSwitch<std::optional<FactorKind>>(name)
      .Case("pre", FactorKind::Pre)
      .Case("forward", FactorKind::Forward)
      .Case("inverse", FactorKind::Inverse)
      .Case("post", FactorKind::Post)
      .Default(std::nullopt);
}

StringRef factorKindName(FactorKind kind) {
  switch (kind) {
  case FactorKind::Pre:
    return "pre";
  case FactorKind::Forward:
    return "forward";
  case FactorKind::Inverse:
    return "inverse";
  case FactorKind::Post:
    return "post";
  }
  llvm_unreachable("unknown NTT factor kind");
}

uint32_t addResidues(uint32_t a, uint32_t b, uint32_t q) {
  uint64_t sum = uint64_t(a) + b;
  return sum >= q ? sum - q : sum;
}

uint32_t subResidues(uint32_t a, uint32_t b, uint32_t q) {
  return a >= b ? a - b : uint64_t(a) + q - b;
}

uint32_t mulResidues(uint32_t a, uint32_t b, uint32_t q) {
  return uint64_t(a) * b % q;
}

uint64_t barrettMu(uint32_t modulus) {
  constexpr uint64_t max = std::numeric_limits<uint64_t>::max();
  return max / modulus + (max % modulus == modulus - 1);
}

static uint32_t powResidue(uint32_t root, unsigned exponent, uint32_t q) {
  uint32_t result = 1;
  for (; exponent != 0; exponent >>= 1) {
    if (exponent & 1)
      result = mulResidues(result, root, q);
    root = mulResidues(root, root, q);
  }
  return result;
}

static std::vector<uint32_t> powers(uint32_t root, unsigned count, uint32_t q) {
  std::vector<uint32_t> values(count, 1);
  for (unsigned i = 1; i < count; ++i)
    values[i] = mulResidues(values[i - 1], root, q);
  return values;
}

static unsigned bitReverse(unsigned index, unsigned width) {
  return llvm::reverseBits(index) >> (32 - width);
}

std::vector<uint32_t> permuteCoefficients(ArrayRef<uint32_t> words) {
  unsigned width = llvm::Log2_32(words.size());
  std::vector<uint32_t> result(words.size());
  for (unsigned j = 0; j < words.size(); ++j)
    result[j] = words[bitReverse(j, width)];
  return result;
}

namespace {

constexpr unsigned batchWords = 2 * wordsPerLine;
constexpr unsigned ratioStart = wordsPerLine + twiddleChains - 1;

// ABI 4 loader/BF/P order from the pinned inline-asm hardware model.
// Physical input address for a butterfly register before the P permutation.
// A large stage reads one line from each half of the same butterfly group.
unsigned address(unsigned distance, unsigned batch, unsigned reg) {
  if (distance < batchWords)
    return batch * batchWords + reg;
  unsigned batchesPerGroup = distance / wordsPerLine;
  unsigned base = (batch / batchesPerGroup) * (2 * distance) +
                  (batch % batchesPerGroup) * wordsPerLine;
  return base + reg / 2 + (reg % 2) * distance;
}

struct Butterfly {
  unsigned low;
  unsigned high;
  unsigned sum;
  unsigned difference;
};

Butterfly butterfly(unsigned distance, unsigned batch, unsigned lane) {
  // P rotates the low register bit to the high position, gathering even
  // butterfly lanes in the first line and odd lanes in the second.
  return {address(distance, batch, 2 * lane),
          address(distance, batch, 2 * lane + 1),
          address(distance, batch, lane),
          address(distance, batch, lane + wordsPerLine)};
}

std::vector<uint32_t> spectrumOrder(unsigned degree) {
  std::vector<uint32_t> labels(degree);
  std::iota(labels.begin(), labels.end(), 0);
  for (unsigned distance = 1; distance < degree; distance *= 2) {
    std::vector<uint32_t> next(degree);
    for (unsigned b = 0; b < degree / batchWords; ++b)
      for (unsigned lane = 0; lane < wordsPerLine; ++lane) {
        auto indices = butterfly(distance, b, lane);
        next[indices.sum] = labels[indices.low];
        next[indices.difference] = labels[indices.high];
      }
    labels = std::move(next);
  }
  return labels;
}

Expected<NttTemplates::Payload> packFactors(ArrayRef<uint32_t> factors,
                                            uint32_t q, bool stage) {
  if (factors.empty() || (stage && factors.front() != 1) ||
      llvm::any_of(factors, [q](uint32_t x) { return x == 0 || x >= q; }))
    return createStringError("invalid physical NTT factor table");
  unsigned batches = factors.size() / wordsPerLine;
  NttTemplates::Payload params;
  params.fill(1);
  llvm::copy(factors.take_front(wordsPerLine), params.begin());
  uint32_t inverseFirst = powResidue(factors.front(), q - 2, q);
  for (unsigned s = 1; s < std::min(twiddleChains, batches); ++s)
    params[wordsPerLine + s - 1] =
        mulResidues(factors[wordsPerLine * s], inverseFirst, q);
  for (unsigned t = 0, after = twiddleChains; after < batches;
       ++t, after *= 2) {
    unsigned before = after - twiddleChains;
    params[ratioStart + t] =
        mulResidues(factors[wordsPerLine * after],
                    powResidue(factors[wordsPerLine * before], q - 2, q), q);
  }
  auto expanded = expandFactors(params, q, batches);
  if (!expanded)
    return expanded.takeError();
  auto mismatch =
      std::mismatch(factors.begin(), factors.end(), expanded->begin());
  if (mismatch.first != factors.end())
    return createStringError("K=8 expansion differs at physical factor %zu",
                             size_t(mismatch.first - factors.begin()));
  return params;
}

} // namespace

Expected<std::vector<uint32_t>>
expandFactors(ArrayRef<uint32_t> payload, uint32_t modulus, unsigned batches) {
  if (modulus < 65537 || payload.size() != templateWords || batches == 0 ||
      batches > 1024 || !llvm::isPowerOf2_32(batches) ||
      llvm::any_of(payload,
                   [modulus](uint32_t x) { return x == 0 || x >= modulus; }))
    return createStringError("invalid K=8 factor payload or batch count");
  unsigned liveChains = std::min(twiddleChains, batches);
  unsigned log = llvm::Log2_32(batches);
  unsigned ratios = log > 3 ? log - 3 : 0;
  if (llvm::any_of(payload.slice(wordsPerLine + liveChains - 1,
                                 twiddleChains - liveChains),
                   [](uint32_t x) { return x != 1; }) ||
      llvm::any_of(payload.drop_front(ratioStart + ratios),
                   [](uint32_t x) { return x != 1; }))
    return createStringError("unused K=8 template words must equal one");

  std::array<uint32_t, twiddleChains> multiplier;
  multiplier[0] = 1;
  for (unsigned s = 1; s < liveChains; ++s)
    multiplier[s] = payload[wordsPerLine + s - 1];
  std::vector<uint32_t> factors;
  factors.reserve(wordsPerLine * batches);
  for (unsigned b = 0; b < batches; ++b) {
    uint32_t &scale = multiplier[b % twiddleChains];
    for (uint32_t lane : payload.take_front(wordsPerLine))
      factors.push_back(mulResidues(lane, scale, modulus));
    if (b + twiddleChains < batches) {
      unsigned ratio = llvm::countr_zero(b / twiddleChains + 1);
      scale = mulResidues(scale, payload[ratioStart + ratio], modulus);
    }
  }
  return factors;
}

Expected<NttTemplates> makeNttTemplates(Ring ring) {
  auto [n, q, psi] = ring;
  unsigned stages = llvm::Log2_32(n);
  unsigned batches = n / batchWords;
  const auto omega = powers(mulResidues(psi, psi, q), n, q);
  const auto twist = powers(psi, 2 * n, q);
  NttTemplates tables;
  auto pre =
      packFactors(permuteCoefficients(ArrayRef(twist).take_front(n)), q, false);
  if (!pre)
    return pre.takeError();
  tables.pre = *pre;

  std::vector<unsigned> labels(n);
  std::iota(labels.begin(), labels.end(), 0);
  std::vector<unsigned> next(n);
  std::vector<uint32_t> factors(n / 2);
  for (unsigned distance = 1; distance < n; distance *= 2) {
    for (unsigned b = 0; b < batches; ++b)
      for (unsigned lane = 0; lane < wordsPerLine; ++lane) {
        auto indices = butterfly(distance, b, lane);
        unsigned low = labels[indices.low], high = labels[indices.high];
        if (high != low + distance)
          return createStringError("invalid forward butterfly pairing");
        unsigned exponent = (low % distance) * (n / (2 * distance));
        factors[b * wordsPerLine + lane] = omega[exponent];
        next[indices.sum] = low;
        next[indices.difference] = high;
      }
    auto payload = packFactors(factors, q, true);
    if (!payload)
      return payload.takeError();
    tables.forward.push_back(*payload);
    labels.swap(next);
  }

  // Track the inverse butterfly's lazy scale as an exponent of omega. If
  // the incoming branches have scales alpha and beta, the multiplier is
  // alpha/beta. The odd outgoing branch retains the forward twiddle scale.
  std::vector<unsigned> scale(n, 0), nextScale(n);
  for (unsigned distance = n / 2; distance != 0; distance /= 2) {
    for (unsigned b = 0; b < batches; ++b)
      for (unsigned lane = 0; lane < wordsPerLine; ++lane) {
        auto indices = butterfly(distance, b, lane);
        unsigned low = labels[indices.sum], high = labels[indices.difference];
        if (high != low + distance)
          return createStringError("invalid inverse butterfly pairing");
        unsigned alpha = scale[indices.sum], beta = scale[indices.difference];
        factors[b * wordsPerLine + lane] = omega[(n + alpha - beta) % n];
        next[indices.low] = low;
        next[indices.high] = high;
        nextScale[indices.low] = alpha;
        nextScale[indices.high] =
            (alpha + (low % distance) * (n / (2 * distance))) % n;
      }
    auto payload = packFactors(factors, q, true);
    if (!payload)
      return payload.takeError();
    tables.inverse.push_back(*payload);
    labels.swap(next);
    scale.swap(nextScale);
  }

  uint32_t invN = powResidue(n % q, q - 2, q);
  std::vector<uint32_t> post(n);
  for (unsigned j = 0; j < n; ++j) {
    if (labels[j] != j)
      return createStringError(
          "inverse stages did not restore BR coefficients");
    unsigned exponent =
        (2 * n - 2 * scale[j] + 2 * n - bitReverse(j, stages)) % (2 * n);
    post[j] = mulResidues(invN, twist[exponent], q);
  }
  auto payload = packFactors(post, q, false);
  if (!payload)
    return payload.takeError();
  tables.post = *payload;
  return tables;
}

std::vector<uint32_t> runStage(ArrayRef<uint32_t> input,
                               ArrayRef<uint32_t> factors, uint32_t modulus,
                               unsigned stage, bool inverse) {
  unsigned distance =
      1u << (inverse ? llvm::Log2_32(input.size()) - 1 - stage : stage);
  std::vector<uint32_t> output(input.size());
  for (unsigned b = 0; b < input.size() / batchWords; ++b)
    for (unsigned lane = 0; lane < wordsPerLine; ++lane) {
      auto [low, high, sum, difference] = butterfly(distance, b, lane);
      if (inverse) {
        std::swap(low, sum);
        std::swap(high, difference);
      }
      uint32_t a = input[low];
      uint32_t product =
          mulResidues(input[high], factors[b * wordsPerLine + lane], modulus);
      output[sum] = addResidues(a, product, modulus);
      output[difference] = subResidues(a, product, modulus);
    }
  return output;
}

std::vector<uint32_t> packSpectrum(ArrayRef<uint32_t> natural) {
  auto order = spectrumOrder(natural.size());
  for (uint32_t &index : order)
    index = natural[index];
  return order;
}

std::vector<uint32_t> unpackSpectrum(ArrayRef<uint32_t> physical) {
  auto order = spectrumOrder(physical.size());
  std::vector<uint32_t> natural(physical.size());
  for (unsigned i = 0; i < order.size(); ++i)
    natural[order[i]] = physical[i];
  return natural;
}

} // namespace hpu::target
