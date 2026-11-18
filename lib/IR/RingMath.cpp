#include "RingMath.h"

#include "llvm/Support/MathExtras.h"

#include <limits>
#include <numeric>

namespace hpu {

bool isRingDegree(int64_t degree) {
  return degree > 0 && llvm::isPowerOf2_64(degree);
}

uint64_t mulMod(uint64_t lhs, uint64_t rhs, uint64_t modulus) {
  if ((lhs | rhs) <= std::numeric_limits<uint32_t>::max())
    return lhs * rhs % modulus;
  return (llvm::APInt(128, lhs) * llvm::APInt(128, rhs)).urem(modulus);
}

uint64_t powMod(uint64_t base, uint64_t exponent, uint64_t modulus) {
  uint64_t result = 1;
  for (; exponent != 0; exponent >>= 1) {
    if ((exponent & 1) != 0)
      result = mulMod(result, base, modulus);
    base = mulMod(base, base, modulus);
  }
  return result;
}

uint64_t inverseMod(uint64_t value, uint64_t modulus) {
  int64_t lastRemainder = modulus, remainder = value % modulus;
  int64_t lastCoefficient = 0, coefficient = 1;
  while (remainder) {
    int64_t quotient = lastRemainder / remainder;
    int64_t nextRemainder = lastRemainder % remainder;
    int64_t nextCoefficient = lastCoefficient - quotient * coefficient;
    lastRemainder = remainder;
    remainder = nextRemainder;
    lastCoefficient = coefficient;
    coefficient = nextCoefficient;
  }
  if (lastRemainder != 1)
    return 0;
  return lastCoefficient < 0 ? lastCoefficient + int64_t(modulus)
                             : lastCoefficient;
}

bool isOddPrime(uint64_t value) {
  if (value < 3 || value % 2 == 0)
    return false;

  uint64_t oddFactor = value - 1;
  unsigned shifts = llvm::countr_zero(oddFactor);
  oddFactor >>= shifts;

  // These Miller-Rabin bases are deterministic across the uint64_t range.
  for (uint64_t base : {2, 325, 9375, 28178, 450775, 9780504, 1795265022}) {
    if (base % value == 0)
      continue;
    uint64_t power = powMod(base % value, oddFactor, value);
    if (power == 1)
      continue;
    for (unsigned i = 1; i < shifts && power != value - 1; ++i)
      power = mulMod(power, power, value);
    if (power != value - 1)
      return false;
  }
  return true;
}

bool isNegacyclicRoot(int64_t root, int64_t degree, int64_t modulus) {
  // For a power-of-two N, psi^N = -1 gives exact order 2N.
  return modulus > 2 && root > 0 && root < modulus &&
         std::gcd(degree, modulus) == 1 &&
         powMod(root, degree, modulus) == static_cast<uint64_t>(modulus - 1);
}

llvm::APInt modulusProduct(llvm::ArrayRef<int64_t> moduli) {
  llvm::APInt product(1, 1);
  for (uint64_t modulus : moduli) {
    unsigned width = product.getActiveBits() + llvm::bit_width(modulus);
    product = product.zext(width) * llvm::APInt(width, modulus);
  }
  return product;
}

} // namespace hpu
