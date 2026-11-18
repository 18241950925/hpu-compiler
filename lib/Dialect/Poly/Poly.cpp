#include "hpu/Dialect/Poly/Poly.h"

#include "../../IR/RingMath.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/TypeSwitch.h"

#include <numeric>

using namespace mlir;

#include "hpu/Dialect/Poly/PolyOpsDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "hpu/Dialect/Poly/PolyOpsTypes.cpp.inc"

#define GET_OP_CLASSES
#include "hpu/Dialect/Poly/PolyOps.cpp.inc"

namespace hpu::poly {

void HpuPolyDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "hpu/Dialect/Poly/PolyOpsTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "hpu/Dialect/Poly/PolyOps.cpp.inc"
      >();
}

LogicalResult RnsType::verify(llvm::function_ref<InFlightDiagnostic()> error,
                              FlatSymbolRefAttr ring, ArrayRef<int64_t> basis,
                              StringRef domain) {
  if (!ring || basis.empty())
    return error() << "RNS type requires a ring and a nonempty basis";
  if (domain != "coeff" && domain != "ntt")
    return error() << "RNS domain must be coeff or ntt";
  llvm::SmallDenseSet<int64_t> seen;
  for (int64_t limb : basis)
    if (limb < 0 || !seen.insert(limb).second)
      return error() << "RNS basis must contain distinct nonnegative indices";
  return success();
}

LogicalResult RingOp::verify() {
  int64_t degree = getDegreeAttr().getInt();
  if (!isRingDegree(degree))
    return emitOpError("degree must be a positive power of two");
  if (getModuli().empty())
    return emitOpError("requires a nonempty modulus table");
  auto roots = getRoots();
  if (roots && roots->size() != getModuli().size())
    return emitOpError(
        "roots must contain one entry per modulus (0 for no root)");

  llvm::DenseSet<int64_t> seen;
  for (auto [i, modulus] : llvm::enumerate(getModuli())) {
    if (modulus < 2 || !seen.insert(modulus).second)
      return emitOpError("moduli must be distinct and at least 2, found ")
             << modulus;
    int64_t root = roots ? (*roots)[i] : 0;
    if (root != 0 && !isNegacyclicRoot(root, degree, modulus))
      return emitOpError("invalid primitive negacyclic root ")
             << root << " for modulus " << modulus;
  }
  return success();
}

static LogicalResult verifyRns(Operation *use, RnsType type, RingOp ring) {
  if (failed(RnsType::verify([&] { return use->emitOpError(); },
                             type.getRingRef(), type.getBasis(),
                             type.getDomain())))
    return failure();
  auto roots = ring.getRoots();
  for (int64_t limb : type.getBasis()) {
    if (uint64_t(limb) >= ring.getModuli().size())
      return use->emitOpError("basis index ") << limb << " is outside the ring";
    if (type.getDomain() == "ntt" && (!roots || (*roots)[limb] == 0))
      return use->emitOpError("NTT domain requires a declared root for limb ")
             << limb << " (modulus " << ring.getModuli()[limb] << ")";
  }
  return success();
}

static FailureOr<RingOp> resolveRing(Operation *use, RnsType type) {
  auto ref = type.getRingRef();
  if (!ref)
    return use->emitOpError("RNS type requires a ring");
  auto ring = SymbolTable::lookupNearestSymbolFrom<RingOp>(use, ref);
  if (!ring)
    return use->emitOpError("cannot resolve hpupoly.ring ") << ref;
  if (failed(verifyRns(use, type, ring)))
    return failure();
  return ring;
}

LogicalResult verifyTypeInScope(Operation *use, RnsType type) {
  return success(succeeded(resolveRing(use, type)));
}

static FailureOr<RingOp> verifySameRing(Operation *op, RnsType input,
                                        RnsType result) {
  if (input.getRingRef() != result.getRingRef())
    return op->emitOpError("requires the same ring (including its roots)");
  auto ring = resolveRing(op, input);
  if (failed(ring) || failed(verifyRns(op, result, *ring)))
    return failure();
  return *ring;
}

static bool isSubsequence(ArrayRef<int64_t> subset, ArrayRef<int64_t> basis) {
  for (int64_t limb : basis)
    if (!subset.empty() && subset.front() == limb)
      subset = subset.drop_front();
  return subset.empty();
}

LogicalResult SelectLimbsOp::verify() {
  RnsType input = getInput().getType();
  RnsType result = getResult().getType();
  if (input.getDomain() != result.getDomain() ||
      !isSubsequence(result.getBasis(), input.getBasis()))
    return emitOpError("result must select a subsequence of the input basis "
                       "without changing domain");
  return success(succeeded(verifySameRing(*this, input, result)));
}

LogicalResult AssembleOp::verify() {
  RnsType result = getResult().getType();
  auto ring = resolveRing(*this, result);
  if (failed(ring))
    return failure();
  if (getLimbs().size() != result.getBasis().size())
    return emitOpError(
        "requires one single-limb operand per result basis index");
  for (auto [operand, expected] :
       llvm::zip_equal(getLimbs(), result.getBasis())) {
    auto type = cast<RnsType>(operand.getType());
    if (type.getRingRef() != result.getRingRef() ||
        type.getDomain() != result.getDomain() || type.getBasis().size() != 1 ||
        type.getBasis().front() != expected)
      return emitOpError(
                 "expected matching single-limb operand for basis index ")
             << expected << " in result order";
  }
  return success();
}

LogicalResult AddOp::verify() {
  return verifyTypeInScope(*this, getResult().getType());
}

LogicalResult SubOp::verify() {
  return verifyTypeInScope(*this, getResult().getType());
}

LogicalResult MulPointwiseOp::verify() {
  return verifyTypeInScope(*this, getResult().getType());
}

static LogicalResult verifyTransform(Operation *op, RnsType input,
                                     RnsType result, StringRef from,
                                     StringRef to) {
  if (input.getBasis() != result.getBasis() || input.getDomain() != from ||
      result.getDomain() != to)
    return op->emitOpError("expected ")
           << from << " to " << to << " on the same ordered basis";
  return success(succeeded(verifySameRing(op, input, result)));
}

LogicalResult NttOp::verify() {
  return verifyTransform(*this, getInput().getType(), getResult().getType(),
                         "coeff", "ntt");
}

LogicalResult InttOp::verify() {
  return verifyTransform(*this, getInput().getType(), getResult().getType(),
                         "ntt", "coeff");
}

LogicalResult AutomorphismOp::verify() {
  // 2N is a power of two, so its invertible exponents are exactly the odd ones.
  if (getGAttr().getInt() % 2 == 0)
    return emitOpError("g must be invertible modulo 2N (odd)");
  return verifyTypeInScope(*this, getResult().getType());
}

static LogicalResult verifyCrtBasis(Operation *op, RingOp ring,
                                    ArrayRef<int64_t> basis) {
  for (auto [i, limb] : llvm::enumerate(basis))
    for (int64_t previous : basis.take_front(i))
      if (std::gcd(ring.getModuli()[limb], ring.getModuli()[previous]) != 1)
        return op->emitOpError(
                   "CRT requires pairwise coprime moduli at basis indices ")
               << previous << " and " << limb;
  return success();
}

LogicalResult ExtendBasisOp::verify() {
  RnsType input = getInput().getType();
  RnsType result = getResult().getType();
  if (getMode() != "canonical" && getMode() != "unreduced_crt")
    return emitOpError("mode must be canonical or unreduced_crt");
  if (input.getDomain() != "coeff" || result.getDomain() != "coeff" ||
      input.getBasis().size() >= result.getBasis().size() ||
      !isSubsequence(input.getBasis(), result.getBasis()))
    return emitOpError("expected a proper coefficient-basis extension in "
                       "preserved limb order");
  auto ring = verifySameRing(*this, input, result);
  return failed(ring) ? failure()
                      : verifyCrtBasis(*this, *ring, input.getBasis());
}

static LogicalResult verifyDivision(Operation *op, RnsType input,
                                    RnsType result, std::optional<int64_t> t) {
  ArrayRef<int64_t> retained = result.getBasis();
  if (input.getDomain() != "coeff" || result.getDomain() != "coeff" ||
      retained.size() >= input.getBasis().size() ||
      !isSubsequence(retained, input.getBasis()))
    return op->emitOpError("expected a proper coefficient sub-basis in "
                           "preserved limb order");
  auto ring = verifySameRing(op, input, result);
  if (failed(ring))
    return failure();
  if (t && *t < 2)
    return op->emitOpError("requires plaintext modulus t >= 2");

  SmallVector<int64_t> dropped;
  for (int64_t limb : input.getBasis()) {
    if (!retained.empty() && retained.front() == limb)
      retained = retained.drop_front();
    else
      dropped.push_back(limb);
  }
  if (failed(verifyCrtBasis(op, *ring, dropped)))
    return failure();
  auto moduli = ring->getModuli();
  for (int64_t limb : dropped) {
    int64_t modulus = moduli[limb];
    if (!t && modulus % 2 == 0)
      return op->emitOpError(
          "divide_round requires an odd dropped-basis product");
    if (t && std::gcd(modulus, *t) != 1)
      return op->emitOpError(
          "dropped-basis product must be invertible modulo t");
    for (int64_t kept : result.getBasis())
      if (std::gcd(modulus, moduli[kept]) != 1)
        return op->emitOpError(
                   "dropped-basis product is not invertible at retained limb ")
               << kept << " (modulus " << moduli[kept] << ")";
  }
  return success();
}

LogicalResult DivideRoundOp::verify() {
  return verifyDivision(*this, getInput().getType(), getResult().getType(),
                        std::nullopt);
}

LogicalResult DivideModTOp::verify() {
  return verifyDivision(*this, getInput().getType(), getResult().getType(),
                        getTAttr().getInt());
}

LogicalResult CkksNodeOp::verify() {
  if (getNodeAttr().getInt() < 0 || getSourceOp().empty() ||
      getFamily().empty() || getComponents().size() < 2)
    return emitOpError(
        "requires a CKKS node, key family and at least two components");
  auto first = cast<RnsType>(getComponents().front().getType());
  auto ring = resolveRing(*this, first);
  if (failed(ring))
    return failure();
  if (first.getDomain() != "ntt" ||
      !llvm::all_of(getComponents(),
                    [&](Value value) { return value.getType() == first; }))
    return emitOpError("CKKS node components must have the same NTT type");
  for (auto [index, limb] : llvm::enumerate(first.getBasis()))
    if (limb != int64_t(index))
      return emitOpError("CKKS node requires an active Q prefix");
  const auto &scale = getScaleAttr().getValue();
  unsigned bits =
      modulusProduct(ring->getModuli().take_front(first.getBasis().size()))
          .getActiveBits();
  if (!scale.isFinite() || scale.isZero() || scale.isNegative() ||
      llvm::ilogb(scale) >= int64_t(bits))
    return emitOpError("CKKS node scale must be positive finite f64 within the "
                       "active Q bit width");
  return success();
}

} // namespace hpu::poly
