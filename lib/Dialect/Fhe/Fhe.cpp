#include "hpu/Dialect/Fhe/Fhe.h"

#include "../../IR/RingMath.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/TypeSwitch.h"

#include <algorithm>
#include <numeric>

using namespace mlir;

#include "hpu/Dialect/Fhe/FheOpsDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "hpu/Dialect/Fhe/FheOpsTypes.cpp.inc"

#define GET_OP_CLASSES
#include "hpu/Dialect/Fhe/FheOps.cpp.inc"

namespace hpu::fhe {

void HpuFheDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "hpu/Dialect/Fhe/FheOpsTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "hpu/Dialect/Fhe/FheOps.cpp.inc"
      >();
}

static bool isScale(FloatAttr value) {
  return value && value.getType().isF64() && value.getValue().isFinite() &&
         !value.getValue().isZero() && !value.getValue().isNegative();
}

LogicalResult
CiphertextType::verify(llvm::function_ref<InFlightDiagnostic()> error,
                       FlatSymbolRefAttr context, StringRef family,
                       int64_t level, int64_t components, Attribute metadata) {
  if (!context || family.empty() || level < 1 || components < 2)
    return error() << "ciphertext requires a context, key family, positive "
                      "level and at least two components";
  if (!metadata)
    return success();
  if (auto factor = dyn_cast<IntegerAttr>(metadata)) {
    if (factor.getType().isSignlessInteger(64) && factor.getInt() > 0)
      return success();
  } else if (isScale(dyn_cast<FloatAttr>(metadata))) {
    return success();
  }
  return error() << "ciphertext metadata must be a positive finite f64 scale "
                    "or a positive i64 correction factor";
}

LogicalResult
PlaintextType::verify(llvm::function_ref<InFlightDiagnostic()> error,
                      FlatSymbolRefAttr context, StringRef encoding,
                      std::optional<int64_t> level, StringAttr domain,
                      FloatAttr scale) {
  if (!context || (encoding != "encoded" && encoding != "prepared"))
    return error()
           << "plaintext requires a context and encoded or prepared form";
  if (!level) {
    if (domain || scale || encoding == "prepared")
      return error()
             << "plaintext domain, scale and prepared form require a level";
    return success();
  }
  if (*level < 1 || !domain ||
      (domain.getValue() != "coeff" && domain.getValue() != "ntt"))
    return error() << "level-specific plaintext requires a positive level "
                      "and coeff or ntt domain";
  if (scale && !isScale(scale))
    return error() << "plaintext scale must be a positive finite f64";
  return success();
}

LogicalResult
EvaluationKeyType::verify(llvm::function_ref<InFlightDiagnostic()> error,
                          FlatSymbolRefAttr context, StringRef family,
                          StringRef purpose, StringRef algorithm,
                          std::optional<int64_t> galoisElement) {
  if (!context || family.empty() || algorithm.empty())
    return error() << "evaluation key requires a context, family and algorithm";
  if (purpose == "relin" && !galoisElement)
    return success();
  if (purpose == "galois" && galoisElement && *galoisElement > 0)
    return success();
  return error() << "expected relin key or galois key with a positive element";
}

static LogicalResult verifyBfvAux(ContextOp context,
                                  const llvm::DenseSet<int64_t> &qp) {
  ArrayAttr entries = context.getBfvAuxAttr();
  if (!entries)
    return success();
  if (context.getScheme() != "bfv")
    return context.emitOpError("bfv_aux is only valid for BFV");

  llvm::DenseSet<int64_t> levels;
  for (Attribute entry : entries) {
    auto row = dyn_cast<DictionaryAttr>(entry);
    if (!row)
      return context.emitOpError("bfv_aux requires per-level dictionaries");
    auto level = row.getAs<IntegerAttr>("level");
    auto b = row.getAs<DenseI64ArrayAttr>("b");
    auto msk = row.getAs<IntegerAttr>("m_sk");
    auto roots = row.getAs<DenseI64ArrayAttr>("roots");
    if (!level || !level.getType().isSignlessInteger(64) ||
        level.getInt() < 1 || uint64_t(level.getInt()) > context.getQ().size())
      return context.emitOpError(
          "bfv_aux requires a level within the active Q range");
    if (!levels.insert(level.getInt()).second)
      return context.emitOpError("duplicate bfv_aux entry for level ")
             << level.getInt();
    if (!b || b.empty() || !msk || !msk.getType().isSignlessInteger(64) ||
        !roots || roots.size() != b.size() + 1)
      return context.emitOpError(
                 "bfv_aux requires a nonempty B, m_sk and roots at level ")
             << level.getInt();

    SmallVector<int64_t> moduli(b.asArrayRef());
    moduli.push_back(msk.getInt());
    llvm::DenseSet<int64_t> seen;
    for (auto [modulus, root] : llvm::zip_equal(moduli, roots.asArrayRef())) {
      if (modulus < 3 || !isOddPrime(modulus) || qp.contains(modulus) ||
          !seen.insert(modulus).second ||
          std::gcd(modulus, context.getTAttr().getInt()) != 1)
        return context.emitOpError(
                   "invalid or overlapping BFV auxiliary modulus ")
               << modulus << " at level " << level.getInt();
      if (!isNegacyclicRoot(root, context.getDegreeAttr().getInt(), modulus))
        return context.emitOpError("invalid BFV auxiliary root for modulus ")
               << modulus << " at level " << level.getInt();
    }
  }
  return success();
}

LogicalResult ContextOp::verify() {
  if (getScheme() != "ckks" && getScheme() != "bfv" && getScheme() != "bgv")
    return emitOpError("expected scheme ckks, bfv or bgv");
  int64_t degree = getDegreeAttr().getInt();
  if (!isRingDegree(degree))
    return emitOpError("degree must be a positive power of two");
  if (getKeyswitch() != "hybrid-rns-v1")
    return emitOpError("expected keyswitch algorithm hybrid-rns-v1");
  if (getQ().empty() || getP().empty())
    return emitOpError("requires nonempty Q and P bases");
  if (getRoots().size() != getQ().size() + getP().size())
    return emitOpError(
        "roots must list one root per modulus in Q followed by P");

  IntegerAttr t = getTAttr();
  if (getScheme() == "ckks" && t)
    return emitOpError("CKKS does not declare a plaintext modulus t");
  if (getScheme() != "ckks" && (!t || t.getInt() < 2))
    return emitOpError("BFV and BGV require plaintext modulus t >= 2");

  llvm::DenseSet<int64_t> seen;
  for (auto [modulus, root] : llvm::zip_equal(
           llvm::concat<const int64_t>(getQ(), getP()), getRoots())) {
    if (modulus < 3 || !isOddPrime(modulus) || !seen.insert(modulus).second)
      return emitOpError("Q and P must contain distinct odd primes, found ")
             << modulus;
    if (!isNegacyclicRoot(root, degree, modulus))
      return emitOpError("invalid primitive negacyclic root ")
             << root << " for modulus " << modulus;
    if (t && std::gcd(t.getInt(), modulus) != 1)
      return emitOpError("plaintext modulus t must be coprime to Q and P");
  }

  llvm::APInt pProduct = modulusProduct(getP());
  size_t start = 0;
  for (int64_t size : getDigitSizes()) {
    if (size <= 0 || uint64_t(size) > getQ().size() - start)
      return emitOpError("digit_sizes must partition Q into nonempty groups");
    llvm::APInt digitProduct = modulusProduct(getQ().slice(start, size));
    unsigned width =
        std::max(pProduct.getBitWidth(), digitProduct.getBitWidth());
    if (pProduct.zextOrTrunc(width).ule(digitProduct.zextOrTrunc(width)))
      return emitOpError("product of P must exceed each Q digit product");
    start += size;
  }
  if (start != getQ().size())
    return emitOpError("digit_sizes must cover all of Q");
  return verifyBfvAux(*this, seen);
}

using ReportError = llvm::function_ref<LogicalResult(const Twine &)>;

static FailureOr<ContextOp>
lookupContext(Operation *scope, FlatSymbolRefAttr ref, ReportError error) {
  if (ref && scope)
    if (auto context =
            SymbolTable::lookupNearestSymbolFrom<ContextOp>(scope, ref))
      return context;
  return error(Twine("cannot resolve hpufhe.context @") +
               (ref ? ref.getValue() : StringRef("<missing>")));
}

static LogicalResult verifyLevel(ContextOp context, int64_t level,
                                 ReportError error) {
  if (level < 1 || uint64_t(level) > context.getQ().size())
    return error(Twine("active Q level ") + Twine(level) + " is outside [1, " +
                 Twine(context.getQ().size()) + "]");
  return success();
}

static LogicalResult verifyScale(ContextOp context, int64_t level,
                                 FloatAttr scale, ReportError error) {
  if (!isScale(scale))
    return error("CKKS scale must be a positive finite f64");
  unsigned bits =
      modulusProduct(context.getQ().take_front(level)).getActiveBits();
  if (llvm::ilogb(scale.getValue()) >= static_cast<int64_t>(bits))
    return error(Twine("CKKS scale exceeds the active Q bit width (") +
                 Twine(bits) + ")");
  return success();
}

static LogicalResult verifyCiphertextMetadata(ContextOp context, int64_t level,
                                              Attribute metadata,
                                              ReportError error) {
  if (context.getScheme() == "ckks")
    return verifyScale(context, level, dyn_cast_if_present<FloatAttr>(metadata),
                       error);
  if (context.getScheme() == "bfv") {
    if (metadata)
      return error("BFV ciphertext cannot carry a scale or correction factor");
    return success();
  }
  auto factor = dyn_cast_if_present<IntegerAttr>(metadata);
  auto t = context.getTAttr().getInt();
  if (!factor || !factor.getType().isSignlessInteger(64) ||
      factor.getInt() <= 0 || factor.getInt() >= t ||
      std::gcd(factor.getInt(), t) != 1)
    return error("BGV correction factor must be a canonical unit modulo t");
  return success();
}

static FailureOr<ContextOp>
verifyCiphertext(Operation *scope, CiphertextType type, ReportError error) {
  auto context = lookupContext(scope, type.getContextRef(), error);
  if (failed(context) ||
      failed(verifyLevel(*context, type.getLevel(), error)) ||
      failed(verifyCiphertextMetadata(*context, type.getLevel(),
                                      type.getMetadata(), error)))
    return failure();
  if (type.getFamily().empty() || type.getComponents() < 2)
    return error("ciphertext needs a key family and at least two components");
  return *context;
}

static LogicalResult verifyKey(ContextOp context, EvaluationKeyType type,
                               ReportError error) {
  if (type.getAlgorithm() != context.getKeyswitch())
    return error("evaluation key algorithm does not match the context");
  if (type.getFamily().empty())
    return error("evaluation key requires a key family");
  auto galois = type.getGaloisElement();
  if (type.getPurpose() == "relin" && !galois)
    return success();
  uint64_t order = 2 * uint64_t(context.getDegreeAttr().getInt());
  if (type.getPurpose() == "galois" && galois && *galois > 0 &&
      uint64_t(*galois) < order && std::gcd(uint64_t(*galois), order) == 1)
    return success();
  return error("invalid evaluation key purpose or Galois unit modulo 2N");
}

LogicalResult verifyTypeInScope(Operation *use, Type type) {
  auto error = [&](const Twine &message) -> LogicalResult {
    return use->emitOpError() << message;
  };
  if (auto ciphertext = dyn_cast<CiphertextType>(type))
    return success(succeeded(verifyCiphertext(use, ciphertext, error)));
  if (auto key = dyn_cast<EvaluationKeyType>(type)) {
    auto context = lookupContext(use, key.getContextRef(), error);
    return failed(context) ? failure() : verifyKey(*context, key, error);
  }
  if (auto plaintext = dyn_cast<PlaintextType>(type)) {
    auto context = lookupContext(use, plaintext.getContextRef(), error);
    if (failed(context))
      return failure();
    auto level = plaintext.getLevel();
    if (level && failed(verifyLevel(*context, *level, error)))
      return failure();
    if (context->getScheme() == "ckks") {
      if (!level)
        return error("CKKS plaintext needs a level, domain and scale");
      return verifyScale(*context, *level, plaintext.getScale(), error);
    }
    if (plaintext.getScale())
      return error("BFV and BGV plaintext have no CKKS scale");
    return success();
  }
  return error("expected hpufhe ciphertext, plaintext or evaluation key type");
}

static Operation *getScope(Value value) {
  Block *block = value.getParentBlock();
  return block ? block->getParentOp() : nullptr;
}

static uint64_t balancedFactor(int64_t lhs, int64_t rhs, int64_t t) {
  if (lhs == rhs)
    return lhs;
  int64_t ratio = mulMod(inverseMod(lhs, t), rhs, t);
  auto magnitude = [t](int64_t residue) -> uint64_t {
    return std::min(residue, t - residue);
  };
  int64_t best = ratio;
  uint64_t bestCost = magnitude(ratio) + 1;

  // Follow modified-SEAL's Euclidean candidates and keep the first minimum.
  int64_t previousA = t, a = ratio;
  int64_t previousB = 0, b = 1;
  while (a != 0) {
    int64_t quotient = previousA / a;
    int64_t nextA = previousA % a;
    int64_t nextB = previousB - quotient * b;
    previousA = a;
    previousB = b;
    a = nextA;
    b = nextB;
    if (std::gcd(a, t) != 1)
      continue;
    uint64_t cost = magnitude(a) + magnitude(b < 0 ? b + t : b);
    if (cost < bestCost) {
      best = a;
      bestCost = cost;
    }
  }
  return mulMod(best, lhs, t);
}

static LogicalResult inferBinaryReturnTypes(std::optional<Location> loc,
                                            StringRef opName, bool multiply,
                                            ValueRange operands,
                                            SmallVectorImpl<Type> &results) {
  auto error = [&](const Twine &message) {
    return emitOptionalError(loc, "'", opName, "' op ", message);
  };
  if (operands.size() != 2)
    return error("expects two ciphertext operands");
  auto lhs = dyn_cast<CiphertextType>(operands[0].getType());
  auto rhs = dyn_cast<CiphertextType>(operands[1].getType());
  if (!lhs || !rhs)
    return error("expects two ciphertext operands");
  if (lhs.getContextRef() != rhs.getContextRef() ||
      lhs.getFamily() != rhs.getFamily() || lhs.getLevel() != rhs.getLevel())
    return error("requires the same context, key family and active Q level");
  if (multiply && (lhs.getComponents() != 2 || rhs.getComponents() != 2))
    return error("requires two-component ciphertexts");
  if (!multiply && lhs.getComponents() != rhs.getComponents())
    return error("requires matching ciphertext component counts");
  Operation *scope = getScope(operands.front());
  auto context = verifyCiphertext(scope, lhs, error);
  if (failed(context) || failed(verifyCiphertext(scope, rhs, error)))
    return failure();

  Attribute metadata = lhs.getMetadata();
  if (context->getScheme() == "ckks") {
    auto lhsScale = cast<FloatAttr>(metadata);
    auto rhsScale = cast<FloatAttr>(rhs.getMetadata());
    if (multiply) {
      llvm::APFloat scale = lhsScale.getValue();
      scale.multiply(rhsScale.getValue(), llvm::APFloat::rmNearestTiesToEven);
      metadata = FloatAttr::get(lhsScale.getType(), scale);
    } else if (lhsScale != rhsScale) {
      return error("requires numerically equal CKKS scales");
    }
  } else if (context->getScheme() == "bgv") {
    int64_t t = context->getTAttr().getInt();
    auto lhsFactor = cast<IntegerAttr>(metadata);
    int64_t left = lhsFactor.getInt();
    int64_t right = cast<IntegerAttr>(rhs.getMetadata()).getInt();
    uint64_t factor =
        multiply ? mulMod(left, right, t) : balancedFactor(left, right, t);
    metadata = IntegerAttr::get(lhsFactor.getType(), factor);
  }
  if (failed(
          verifyCiphertextMetadata(*context, lhs.getLevel(), metadata, error)))
    return failure();
  results.push_back(CiphertextType::get(
      lhs.getContext(), lhs.getContextRef(), lhs.getFamily(), lhs.getLevel(),
      multiply ? 3 : lhs.getComponents(), metadata));
  return success();
}

LogicalResult AddOp::inferReturnTypes(MLIRContext *,
                                      std::optional<Location> loc,
                                      ValueRange operands, DictionaryAttr,
                                      OpaqueProperties, RegionRange,
                                      SmallVectorImpl<Type> &results) {
  return inferBinaryReturnTypes(loc, getOperationName(), false, operands,
                                results);
}

LogicalResult SubOp::inferReturnTypes(MLIRContext *,
                                      std::optional<Location> loc,
                                      ValueRange operands, DictionaryAttr,
                                      OpaqueProperties, RegionRange,
                                      SmallVectorImpl<Type> &results) {
  return inferBinaryReturnTypes(loc, getOperationName(), false, operands,
                                results);
}

LogicalResult MultiplyOp::inferReturnTypes(MLIRContext *,
                                           std::optional<Location> loc,
                                           ValueRange operands, DictionaryAttr,
                                           OpaqueProperties, RegionRange,
                                           SmallVectorImpl<Type> &results) {
  return inferBinaryReturnTypes(loc, getOperationName(), true, operands,
                                results);
}

LogicalResult RelinearizeOp::inferReturnTypes(MLIRContext *,
                                              std::optional<Location> loc,
                                              ValueRange operands,
                                              DictionaryAttr, OpaqueProperties,
                                              RegionRange,
                                              SmallVectorImpl<Type> &results) {
  auto error = [&](const Twine &message) {
    return emitOptionalError(loc, "'hpufhe.relinearize' op ", message);
  };
  if (operands.size() != 2)
    return error("expects a ciphertext and an evaluation key");
  auto input = dyn_cast<CiphertextType>(operands[0].getType());
  auto key = dyn_cast<EvaluationKeyType>(operands[1].getType());
  if (!input || !key || input.getComponents() != 3)
    return error("expects a three-component ciphertext and an evaluation key");
  if (key.getContextRef() != input.getContextRef() ||
      key.getFamily() != input.getFamily() || key.getPurpose() != "relin")
    return error("requires a relin key with the same context and key family");
  auto context = verifyCiphertext(getScope(operands.front()), input, error);
  if (failed(context) || failed(verifyKey(*context, key, error)))
    return failure();
  results.push_back(CiphertextType::get(
      input.getContext(), input.getContextRef(), input.getFamily(),
      input.getLevel(), 2, input.getMetadata()));
  return success();
}

LogicalResult RescaleOp::inferReturnTypes(MLIRContext *,
                                          std::optional<Location> loc,
                                          ValueRange operands, DictionaryAttr,
                                          OpaqueProperties, RegionRange,
                                          SmallVectorImpl<Type> &results) {
  auto error = [&](const Twine &message) {
    return emitOptionalError(loc, "'hpufhe.rescale' op ", message);
  };
  auto input = operands.size() == 1
                   ? dyn_cast<CiphertextType>(operands.front().getType())
                   : CiphertextType();
  if (!input || (input.getComponents() != 2 && input.getComponents() != 3))
    return error("expects one two- or three-component ciphertext");
  auto context = verifyCiphertext(getScope(operands.front()), input, error);
  if (failed(context))
    return failure();
  if (context->getScheme() != "ckks" || input.getLevel() < 2)
    return error("requires CKKS and at least two active Q limbs");

  int64_t level = input.getLevel() - 1;
  auto inputScale = cast<FloatAttr>(input.getMetadata());
  llvm::APFloat scale = inputScale.getValue();
  llvm::APFloat divisor(llvm::APFloat::IEEEdouble());
  divisor.convertFromAPInt(llvm::APInt(64, context->getQ()[level]), false,
                           llvm::APFloat::rmNearestTiesToEven);
  scale.divide(divisor, llvm::APFloat::rmNearestTiesToEven);
  auto metadata = FloatAttr::get(inputScale.getType(), scale);
  if (failed(verifyScale(*context, level, metadata, error)))
    return failure();
  results.push_back(CiphertextType::get(
      input.getContext(), input.getContextRef(), input.getFamily(), level,
      input.getComponents(), metadata));
  return success();
}

LogicalResult
ModSwitchOp::inferReturnTypes(MLIRContext *, std::optional<Location> loc,
                              ValueRange operands, DictionaryAttr attrs,
                              OpaqueProperties properties, RegionRange,
                              SmallVectorImpl<Type> &results) {
  auto error = [&](const Twine &message) {
    return emitOptionalError(loc, "'hpufhe.mod_switch' op ", message);
  };
  auto input = operands.size() == 1
                   ? dyn_cast<CiphertextType>(operands.front().getType())
                   : CiphertextType();
  if (!input)
    return error("expects one ciphertext");
  auto context = verifyCiphertext(getScope(operands.front()), input, error);
  if (failed(context))
    return failure();
  if (context->getScheme() != "bfv" && context->getScheme() != "bgv")
    return error("requires a BFV or BGV ciphertext");
  auto *props = properties.as<Properties *>();
  auto target =
      props ? props->target_level
            : (attrs ? attrs.getAs<IntegerAttr>("target_level") : nullptr);
  if (!target || !target.getType().isSignlessInteger(64) ||
      input.getLevel() < 2 || target.getInt() != input.getLevel() - 1)
    return error("target_level must be the adjacent lower active Q level");

  int64_t level = target.getInt();
  Attribute metadata = input.getMetadata();
  if (context->getScheme() == "bgv") {
    auto factor = cast<IntegerAttr>(metadata);
    int64_t t = context->getTAttr().getInt();
    metadata = IntegerAttr::get(
        factor.getType(),
        mulMod(factor.getInt(), inverseMod(context->getQ()[level], t), t));
  }
  results.push_back(CiphertextType::get(
      input.getContext(), input.getContextRef(), input.getFamily(), level,
      input.getComponents(), metadata));
  return success();
}

LogicalResult
SetScaleOp::inferReturnTypes(MLIRContext *, std::optional<Location> loc,
                             ValueRange operands, DictionaryAttr attrs,
                             OpaqueProperties properties, RegionRange,
                             SmallVectorImpl<Type> &results) {
  auto error = [&](const Twine &message) {
    return emitOptionalError(loc, "'hpufhe.set_scale' op ", message);
  };
  auto input = operands.size() == 1
                   ? dyn_cast<CiphertextType>(operands.front().getType())
                   : CiphertextType();
  if (!input)
    return error("expects one ciphertext");
  auto context = verifyCiphertext(getScope(operands.front()), input, error);
  if (failed(context))
    return failure();
  if (context->getScheme() != "ckks")
    return error("requires a CKKS ciphertext");
  auto *props = properties.as<Properties *>();
  auto scale = props ? props->scale
                     : (attrs ? attrs.getAs<FloatAttr>("scale") : nullptr);
  if (failed(verifyScale(*context, input.getLevel(), scale, error)))
    return failure();
  results.push_back(CiphertextType::get(
      input.getContext(), input.getContextRef(), input.getFamily(),
      input.getLevel(), input.getComponents(), scale));
  return success();
}

} // namespace hpu::fhe
