#include "hpu/IR/Ckks.h"

#include "hpu/Dialect/Fhe/Fhe.h"
#include "hpu/Dialect/Poly/Poly.h"
#include "hpu/IR/FheLowering.h"
#include "hpu/IR/Program.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

#include <array>
#include <numeric>

using namespace mlir;

namespace hpu::fhe {
namespace {

using Components = SmallVector<Value, 3>;
using KeyDigit = std::array<Value, 2>;

SmallVector<int64_t> indices(int64_t begin, int64_t end) {
  SmallVector<int64_t> basis(end - begin);
  std::iota(basis.begin(), basis.end(), begin);
  return basis;
}

SmallVector<int64_t> activeQP(ContextOp context, int64_t level) {
  auto basis = indices(0, level);
  llvm::append_range(basis,
                     indices(context.getQ().size(),
                             context.getQ().size() + context.getP().size()));
  return basis;
}

std::string portName(StringRef original) {
  std::string escaped;
  for (char c : original) {
    if (c == '/')
      escaped += "%2F";
    else if (c == '%')
      escaped += "%25";
    else if (c == '=')
      escaped += "%3D";
    else
      escaped += c;
  }
  return escaped;
}

struct Port {
  poly::RnsType type;
  std::string name;
  DictionaryAttr metadata;
};

class Lowering {
public:
  Lowering(ModuleOp output, func::FuncOp source, StringRef scheme)
      : output(output), source(source), scheme(scheme),
        builder(output.getContext()) {}

  LogicalResult run();

private:
  ContextOp context(FlatSymbolRefAttr name) {
    return SymbolTable::lookupNearestSymbolFrom<ContextOp>(source, name);
  }
  poly::RnsType rns(ContextOp ctx, ArrayRef<int64_t> basis, StringRef domain);
  Port ciphertextPort(CiphertextType type, StringRef name, int64_t component);
  Port keyPort(EvaluationKeyType type, StringRef name, int64_t level,
               int64_t digit, int64_t component);
  void makeSignature(func::ReturnOp ret);
  LogicalResult lowerCkks(Operation &op);
  LogicalResult lowerModSwitch(Operation &op);
  Components relinearize(RelinearizeOp op, ContextOp context);
  Value changeDomain(Value input, bool inverse);
  Value select(Value input, ArrayRef<int64_t> basis);
  Value divide(Value input, ArrayRef<int64_t> basis);

  template <typename Op, typename... Args>
  Value emit(poly::RnsType type, Args &&...args) {
    auto op = Op::create(builder, current->getLoc(), type,
                         std::forward<Args>(args)...);
    op->setAttr("hpupoly.node", builder.getI64IntegerAttr(node));
    return op.getResult();
  }

  ModuleOp output;
  func::FuncOp source;
  StringRef scheme;
  func::FuncOp entry;
  OpBuilder builder;
  llvm::DenseSet<Value> live;
  llvm::DenseSet<Operation *> declaredRings;
  llvm::DenseMap<Value, Components> ciphertexts;
  llvm::DenseMap<Value, SmallVector<KeyDigit>> keys;
  llvm::DenseMap<Value, int64_t> keyLevels;
  Operation *current = nullptr;
  int64_t node = -1;
};

poly::RnsType Lowering::rns(ContextOp ctx, ArrayRef<int64_t> basis,
                            StringRef domain) {
  if (declaredRings.insert(ctx).second) {
    OpBuilder::InsertionGuard guard(builder);
    if (entry)
      builder.setInsertionPoint(entry);
    else
      builder.setInsertionPointToEnd(output.getBody());
    SmallVector<int64_t> moduli(ctx.getQ());
    llvm::append_range(moduli, ctx.getP());
    auto ring = poly::RingOp::create(
        builder, ctx.getLoc(), ctx.getSymNameAttr(), ctx.getDegreeAttr(),
        builder.getDenseI64ArrayAttr(moduli), ctx.getRootsAttr());
    if (scheme == "ckks")
      ring->setAttr(
          "hpupoly.ckks",
          builder.getDictionaryAttr({
              builder.getNamedAttr("q_count",
                                   builder.getI64IntegerAttr(ctx.getQ().size())),
              builder.getNamedAttr("digit_sizes", ctx.getDigitSizesAttr()),
              builder.getNamedAttr("keyswitch", ctx.getKeyswitchAttr()),
          }));
  }
  return poly::RnsType::get(output.getContext(),
                            FlatSymbolRefAttr::get(ctx.getSymNameAttr()), basis,
                            domain);
}

Port Lowering::ciphertextPort(CiphertextType type, StringRef name,
                              int64_t component) {
  SmallVector<NamedAttribute> metadata{
      builder.getNamedAttr("kind", builder.getStringAttr("ciphertext")),
      builder.getNamedAttr("name", builder.getStringAttr(name)),
      builder.getNamedAttr("family", builder.getStringAttr(type.getFamily())),
      builder.getNamedAttr("level", builder.getI64IntegerAttr(type.getLevel())),
      builder.getNamedAttr("components",
                           builder.getI64IntegerAttr(type.getComponents())),
      builder.getNamedAttr("component", builder.getI64IntegerAttr(component)),
  };
  if (scheme == "ckks")
    metadata.push_back(builder.getNamedAttr("scale", type.getMetadata()));
  else if (scheme == "bgv")
    metadata.push_back(
        builder.getNamedAttr("correction_factor", type.getMetadata()));
  StringRef domain = scheme == "bfv" ? "coeff" : "ntt";
  return {
      rns(context(type.getContextRef()), indices(0, type.getLevel()), domain),
      portName(name) + "/c" + std::to_string(component),
      builder.getDictionaryAttr(metadata)};
}

Port Lowering::keyPort(EvaluationKeyType type, StringRef name, int64_t level,
                       int64_t digit, int64_t component) {
  auto ctx = context(type.getContextRef());
  auto metadata = builder.getDictionaryAttr({
      builder.getNamedAttr("kind", builder.getStringAttr("relin_key")),
      builder.getNamedAttr("name", builder.getStringAttr(name)),
      builder.getNamedAttr("family", builder.getStringAttr(type.getFamily())),
      builder.getNamedAttr("level", builder.getI64IntegerAttr(level)),
      builder.getNamedAttr("components", builder.getI64IntegerAttr(2)),
      builder.getNamedAttr("component", builder.getI64IntegerAttr(component)),
      builder.getNamedAttr("digit", builder.getI64IntegerAttr(digit)),
      builder.getNamedAttr("algorithm",
                           builder.getStringAttr(type.getAlgorithm())),
  });
  return {rns(ctx, activeQP(ctx, level), "ntt"),
          portName(name) + "/d" + std::to_string(digit) + "/c" +
              std::to_string(component),
          metadata};
}

void Lowering::makeSignature(func::ReturnOp ret) {
  SmallVector<Port> inputs, results;
  for (BlockArgument arg : source.getArguments()) {
    auto name = source
                    .getArgAttrOfType<StringAttr>(arg.getArgNumber(),
                                                  "hpufhe.bind_name")
                    .getValue();
    if (auto ct = dyn_cast<CiphertextType>(arg.getType())) {
      for (int64_t c = 0; c < ct.getComponents(); ++c)
        inputs.push_back(ciphertextPort(ct, name, c));
      continue;
    }
    auto key = cast<EvaluationKeyType>(arg.getType());
    int64_t level = keyLevels.lookup(arg);
    int64_t first = 0;
    for (auto [digit, size] :
         llvm::enumerate(context(key.getContextRef()).getDigitSizes())) {
      if (first >= level)
        break;
      for (int64_t c = 0; c < 2; ++c)
        inputs.push_back(keyPort(key, name, level, digit, c));
      first += size;
    }
  }
  for (auto [index, value] : llvm::enumerate(ret.getOperands())) {
    auto name =
        source.getResultAttrOfType<StringAttr>(index, "hpufhe.export_name")
            .getValue();
    auto ct = cast<CiphertextType>(value.getType());
    for (int64_t c = 0; c < ct.getComponents(); ++c)
      results.push_back(ciphertextPort(ct, name, c));
  }
  SmallVector<Type> inputTypes, resultTypes;
  for (const auto &port : inputs)
    inputTypes.push_back(port.type);
  for (const auto &port : results)
    resultTypes.push_back(port.type);
  builder.setInsertionPointToEnd(output.getBody());
  entry =
      func::FuncOp::create(builder, source.getLoc(), source.getName(),
                           builder.getFunctionType(inputTypes, resultTypes));
  Block *body = entry.addEntryBlock();
  unsigned next = 0;
  for (BlockArgument arg : source.getArguments()) {
    auto take = [&]() {
      unsigned index = next++;
      const Port &port = inputs[index];
      entry.setArgAttr(index, "hpupoly.bind_name",
                       builder.getStringAttr(port.name));
      entry.setArgAttr(index, "hpupoly.port", port.metadata);
      auto value = body->getArgument(index);
      value.setLoc(arg.getLoc());
      return value;
    };
    if (auto ct = dyn_cast<CiphertextType>(arg.getType())) {
      for (int64_t c = 0; c < ct.getComponents(); ++c)
        ciphertexts[arg].push_back(take());
    } else {
      auto key = cast<EvaluationKeyType>(arg.getType());
      int64_t first = 0;
      auto sizes = context(key.getContextRef()).getDigitSizes();
      auto &digits = keys[arg];
      digits.resize(sizes.size());
      for (auto [digit, size] : llvm::enumerate(sizes)) {
        if (first >= keyLevels.lookup(arg))
          break;
        digits[digit] = {take(), take()};
        first += size;
      }
    }
  }
  for (auto [index, port] : llvm::enumerate(results)) {
    entry.setResultAttr(index, "hpupoly.export_name",
                        builder.getStringAttr(port.name));
    entry.setResultAttr(index, "hpupoly.port", port.metadata);
  }
  builder.setInsertionPointToStart(body);
}

Value Lowering::changeDomain(Value input, bool inverse) {
  auto type = cast<poly::RnsType>(input.getType());
  auto result = poly::RnsType::get(output.getContext(), type.getRingRef(),
                                   type.getBasis(), inverse ? "coeff" : "ntt");
  return inverse ? emit<poly::InttOp>(result, input)
                 : emit<poly::NttOp>(result, input);
}

Value Lowering::select(Value input, ArrayRef<int64_t> basis) {
  auto type = cast<poly::RnsType>(input.getType());
  if (type.getBasis() == basis)
    return input;
  return emit<poly::SelectLimbsOp>(poly::RnsType::get(output.getContext(),
                                                      type.getRingRef(), basis,
                                                      type.getDomain()),
                                   input);
}

Value Lowering::divide(Value input, ArrayRef<int64_t> basis) {
  auto type = cast<poly::RnsType>(input.getType());
  return emit<poly::DivideRoundOp>(poly::RnsType::get(output.getContext(),
                                                      type.getRingRef(), basis,
                                                      "coeff"),
                                   input);
}

Components Lowering::relinearize(RelinearizeOp op, ContextOp ctx) {
  Value input = op.getInput();
  int64_t level = op.getInput().getType().getLevel();
  auto q = indices(0, level);
  auto qp = activeQP(ctx, level);
  auto qpCoefficients = rns(ctx, qp, "coeff");
  auto qpNtt = rns(ctx, qp, "ntt");
  auto &base = ciphertexts[input];
  Value coefficient = changeDomain(base[2], true);
  std::array<Value, 2> accumulators;
  int64_t first = 0;
  for (auto [digit, size] : llvm::enumerate(ctx.getDigitSizes())) {
    if (first >= level)
      break;
    auto group = indices(first, std::min(first + size, level));
    first += size;
    Value limbGroup = select(coefficient, group);
    Value lifted =
        emit<poly::ExtendBasisOp>(qpCoefficients, limbGroup, "unreduced_crt");
    Value digitNtt = changeDomain(lifted, false);
    for (unsigned c = 0; c < accumulators.size(); ++c) {
      Value key = select(keys[op.getKey()][digit][c], qp);
      Value product = emit<poly::MulPointwiseOp>(qpNtt, digitNtt, key);
      accumulators[c] = accumulators[c]
                            ? emit<poly::AddOp>(qpNtt, accumulators[c], product)
                            : product;
    }
  }
  Components result;
  auto qNtt = rns(ctx, q, "ntt");
  for (auto [c, accumulated] : llvm::enumerate(accumulators)) {
    Value remainder = divide(changeDomain(accumulated, true), q);
    result.push_back(
        emit<poly::AddOp>(qNtt, base[c], changeDomain(remainder, false)));
  }
  return result;
}

LogicalResult Lowering::lowerCkks(Operation &op) {
  Value outputValue = op.getResult(0);
  auto type = cast<CiphertextType>(outputValue.getType());
  ContextOp ctx = context(type.getContextRef());
  Components result;
  auto active = indices(0, type.getLevel());
  auto qNtt = rns(ctx, active, "ntt");
  if (auto mul = dyn_cast<MultiplyOp>(op)) {
    const auto &lhs = ciphertexts[mul.getLhs()];
    const auto &rhs = ciphertexts[mul.getRhs()];
    result.push_back(emit<poly::MulPointwiseOp>(qNtt, lhs[0], rhs[0]));
    Value crossLeft = emit<poly::MulPointwiseOp>(qNtt, lhs[0], rhs[1]);
    Value crossRight = emit<poly::MulPointwiseOp>(qNtt, lhs[1], rhs[0]);
    result.push_back(emit<poly::AddOp>(qNtt, crossLeft, crossRight));
    result.push_back(emit<poly::MulPointwiseOp>(qNtt, lhs[1], rhs[1]));
  } else if (auto relin = dyn_cast<RelinearizeOp>(op)) {
    result = relinearize(relin, ctx);
  } else if (auto rescale = dyn_cast<RescaleOp>(op)) {
    for (Value component : ciphertexts[rescale.getInput()])
      result.push_back(
          changeDomain(divide(changeDomain(component, true), active), false));
  } else if (isa<AddOp, SubOp>(op)) {
    for (auto [lhs, rhs] : llvm::zip_equal(ciphertexts[op.getOperand(0)],
                                           ciphertexts[op.getOperand(1)]))
      result.push_back(isa<AddOp>(op) ? emit<poly::AddOp>(qNtt, lhs, rhs)
                                      : emit<poly::SubOp>(qNtt, lhs, rhs));
  } else if (auto view = dyn_cast<SetScaleOp>(op)) {
    result = ciphertexts[view.getInput()];
  } else {
    return op.emitOpError(
        "CKKS mathematical lowering does not support this operation");
  }
  poly::CkksNodeOp::create(builder, op.getLoc(), result,
                           builder.getI64IntegerAttr(node),
                           builder.getStringAttr(op.getName().getStringRef()),
                           builder.getStringAttr(type.getFamily()),
                           cast<FloatAttr>(type.getMetadata()));
  ciphertexts[outputValue] = std::move(result);
  return success();
}

LogicalResult Lowering::lowerModSwitch(Operation &op) {
  auto modSwitch = dyn_cast<ModSwitchOp>(op);
  if (!modSwitch)
    return op.emitOpError()
           << scheme.upper()
           << " mathematical lowering supports only hpufhe.mod_switch";

  auto type = modSwitch.getResult().getType();
  auto retained = indices(0, type.getLevel());
  const auto &input = ciphertexts[modSwitch.getInput()];
  Components result;
  if (scheme == "bfv") {
    for (Value component : input)
      result.push_back(divide(component, retained));
  } else {
    auto ctx = context(type.getContextRef());
    auto coefficients = rns(ctx, retained, "coeff");
    for (Value component : input) {
      Value reduced = emit<poly::DivideModTOp>(
          coefficients, changeDomain(component, true), ctx.getTAttr());
      result.push_back(changeDomain(reduced, false));
    }
  }
  ciphertexts[modSwitch.getResult()] = std::move(result);
  return success();
}

LogicalResult Lowering::run() {
  auto ret = cast<func::ReturnOp>(source.getBody().front().getTerminator());
  auto isSchemeCiphertext = [&](Type type) {
    auto ct = dyn_cast<CiphertextType>(type);
    return ct && context(ct.getContextRef()).getScheme() == scheme;
  };
  std::string schemeName = scheme.upper();
  for (Type type : source.getResultTypes())
    if (!isSchemeCiphertext(type))
      return source.emitOpError()
             << schemeName << " mathematical lowering requires " << schemeName
             << " ciphertext results";

  for (BlockArgument arg : source.getArguments()) {
    if (isSchemeCiphertext(arg.getType()))
      continue;
    if (scheme == "ckks") {
      auto key = dyn_cast<EvaluationKeyType>(arg.getType());
      if (key && key.getPurpose() == "relin" &&
          context(key.getContextRef()).getScheme() == "ckks")
        continue;
      return emitError(arg.getLoc(),
                       "CKKS mathematical lowering requires a CKKS "
                       "ciphertext or relin key argument");
    }
    return emitError(arg.getLoc())
           << schemeName << " mathematical lowering requires a " << schemeName
           << " ciphertext argument";
  }
  live.insert(ret.operand_begin(), ret.operand_end());
  for (Operation &op :
       llvm::reverse(source.getBody().front().without_terminator()))
    if (live.contains(op.getResult(0))) {
      live.insert(op.operand_begin(), op.operand_end());
      if (auto relin = dyn_cast<RelinearizeOp>(op)) {
        auto &level = keyLevels[relin.getKey()];
        level = std::max(level, relin.getInput().getType().getLevel());
      }
    }
  makeSignature(ret);
  for (auto [index, op] :
       llvm::enumerate(source.getBody().front().without_terminator())) {
    if (!live.contains(op.getResult(0)))
      continue;
    current = &op;
    node = index;
    if (failed(scheme == "ckks" ? lowerCkks(op) : lowerModSwitch(op)))
      return failure();
  }
  SmallVector<Value> outputs;
  for (Value value : ret.getOperands())
    llvm::append_range(outputs, ciphertexts[value]);
  func::ReturnOp::create(builder, ret.getLoc(), outputs);
  return success();
}

template <bool CkksOnly>
struct LowerFhePass
    : PassWrapper<LowerFhePass<CkksOnly>, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerFhePass)

  StringRef getArgument() const final {
    return CkksOnly ? "hpu-lower-ckks" : "hpu-lower-fhe";
  }
  StringRef getDescription() const final {
    return CkksOnly
               ? "Expand CKKS ciphertext and Hybrid key operations to hpupoly"
               : "Expand supported hpufhe programs to hpupoly";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<poly::HpuPolyDialect, func::FuncDialect>();
  }
  void runOnOperation() override {
    auto module = this->getOperation();
    auto lowered = CkksOnly ? lowerCkksToPoly(module) : lowerFheToPoly(module);
    if (failed(lowered))
      return this->signalPassFailure();
    module->setAttrs((**lowered)->getAttrDictionary());
    module->getRegion(0).takeBody((**lowered)->getRegion(0));
  }
};

FailureOr<OwningOpRef<ModuleOp>> lowerToPoly(ModuleOp source, StringRef scheme) {
  if (failed(mlir::verify(source)) || failed(hpu::verifyProgram(source)))
    return failure();
  auto entry = *source.getOps<func::FuncOp>().begin();
  if (scheme.empty()) {
    auto ct = dyn_cast<CiphertextType>(entry.getResultTypes().front());
    if (!ct)
      return entry.emitOpError(
          "mathematical lowering requires ciphertext results");
    auto context = SymbolTable::lookupNearestSymbolFrom<ContextOp>(
        entry, ct.getContextRef());
    scheme = context.getScheme();
    if (scheme != "ckks" && scheme != "bfv" && scheme != "bgv")
      return entry.emitOpError("mathematical lowering does not support scheme ")
             << scheme;
  }
  source.getContext()->getOrLoadDialect<poly::HpuPolyDialect>();
  OwningOpRef<ModuleOp> lowered = ModuleOp::create(source.getLoc());
  if (auto target = source->getAttr("hpu.target"))
    (*lowered)->setAttr("hpu.target", target);
  if (failed(Lowering(*lowered, entry, scheme).run()))
    return failure();

  ConversionTarget legal(*source.getContext());
  legal.addLegalDialect<poly::HpuPolyDialect, func::FuncDialect>();
  legal.addLegalOp<ModuleOp>();
  legal.addIllegalDialect<HpuFheDialect>();
  RewritePatternSet noRewrites(source.getContext());
  if (failed(applyFullConversion(*lowered, legal, std::move(noRewrites))) ||
      failed(mlir::verify(*lowered)) || failed(hpu::verifyProgram(*lowered)))
    return failure();
  return lowered;
}

} // namespace

FailureOr<OwningOpRef<ModuleOp>> lowerCkksToPoly(ModuleOp source) {
  return lowerToPoly(source, "ckks");
}

FailureOr<OwningOpRef<ModuleOp>> lowerFheToPoly(ModuleOp source) {
  return lowerToPoly(source, {});
}

void registerCkksPasses() { PassRegistration<LowerFhePass<true>>(); }

void registerFheLoweringPasses() {
  registerCkksPasses();
  PassRegistration<LowerFhePass<false>>();
}

} // namespace hpu::fhe
