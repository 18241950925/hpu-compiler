#ifndef HPU_LIB_IR_RING_MATH_H
#define HPU_LIB_IR_RING_MATH_H

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"

#include <cstdint>

namespace hpu {

bool isRingDegree(int64_t degree);
bool isOddPrime(uint64_t value);
bool isNegacyclicRoot(int64_t root, int64_t degree, int64_t modulus);
uint64_t mulMod(uint64_t lhs, uint64_t rhs, uint64_t modulus);
uint64_t powMod(uint64_t base, uint64_t exponent, uint64_t modulus);
/// The modulus is in [2, INT64_MAX]. Returns zero for a nonunit.
uint64_t inverseMod(uint64_t value, uint64_t modulus);
llvm::APInt modulusProduct(llvm::ArrayRef<int64_t> moduli);

} // namespace hpu

#endif
