#include "Pipeline.h"

#include "../IR/RingMath.h"
#include "hpu/Dialect/Poly/Poly.h"
#include "hpu/IR/Program.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace hpu::target {

FailureOr<func::FuncOp> getEntry(ModuleOp module) {
  auto functions = module.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(functions))
    return module.emitOpError("requires a single HPU entry");
  func::FuncOp entry = *functions.begin();
  if (!llvm::hasSingleElement(entry.getBody()) || entry.getNumArguments() ||
      entry.getNumResults() ||
      !isa<func::ReturnOp>(entry.getBody().front().getTerminator()))
    return entry.emitOpError("requires one empty-signature command block");
  return entry;
}

LogicalResult checkStage(ModuleOp module, bool allocated) {
  ConversionTarget legal(*module.getContext());
  legal.addLegalOp<ModuleOp, func::FuncOp, func::ReturnOp>();
  if (allocated)
    legal.addLegalOp<BufferOp, BindingOp, CommandOp>();
  else
    legal.addLegalOp<InputOp, FactorsOp, SplatOp, ReduceOp, MulOnlineOp,
                     NttStageOp, InttStageOp, PointwiseOp, ExportOp>();
  RewritePatternSet noRewrites(module.getContext());
  return applyFullConversion(module, legal, std::move(noRewrites));
}

namespace {

using Limbs = SmallVector<Value>;

FailureOr<SmallVector<PolyType>> lowerTypes(Operation *scope,
                                            poly::RnsType type, Location loc) {
  auto ring = SymbolTable::lookupNearestSymbolFrom<poly::RingOp>(
      scope, type.getRingRef());
  auto roots = ring.getRoots();
  auto error = [&] { return emitError(loc, "HPU instruction selection: "); };
  StringRef layout = type.getDomain() == "coeff" ? "coeff_br" : "ntt_physical";
  SmallVector<PolyType> result;
  for (int64_t limb : type.getBasis()) {
    auto lowered = PolyType::getChecked(
        llvm::function_ref<InFlightDiagnostic()>(error), scope->getContext(),
        ring.getDegreeAttr().getInt(), ring.getModuli()[limb],
        roots ? (*roots)[limb] : int64_t(0), layout, int64_t(0));
    if (!lowered)
      return failure();
    result.push_back(lowered);
  }
  return result;
}

struct Port {
  std::string name;
  DictionaryAttr info;
};

Port limbPort(OpBuilder &builder, llvm::StringSet<> &names, StringRef name,
              int64_t limb, unsigned position, size_t count,
              DictionaryAttr scheme) {
  if (count == 1 && !scheme)
    return {name.str(), {}};
  std::string base = (name + "/q" + Twine(limb)).str();
  std::string unique = base;
  for (unsigned i = 1; !names.insert(unique).second; ++i)
    unique = base + "/" + std::to_string(i);
  SmallVector<NamedAttribute> info{
      builder.getNamedAttr("polynomial", builder.getStringAttr(name)),
      builder.getNamedAttr("position", builder.getI64IntegerAttr(position)),
  };
  if (scheme)
    info.push_back(builder.getNamedAttr("scheme", scheme));
  return {std::move(unique), builder.getDictionaryAttr(info)};
}

class Selection {
public:
  Selection(func::FuncOp source, func::FuncOp targetEntry,
            const TargetConfig &target)
      : source(source), builder(source.getContext()), target(target),
        loc(source.getLoc()) {
    builder.setInsertionPointToStart(targetEntry.addEntryBlock());
  }

  LogicalResult run();

private:
  LogicalResult lowerInputs();
  LogicalResult lowerOutputs(func::ReturnOp ret);
  FailureOr<Limbs> lower(Operation &op);
  FailureOr<Value> transform(Value input, bool inverse);
  FailureOr<Value> applyFactors(Value input, Value templateValue,
                                Opcode opcode);
  Limbs extend(poly::ExtendBasisOp op, ArrayRef<PolyType> types);
  Limbs divide(poly::DivideRoundOp op);
  FailureOr<Limbs> divideModT(poly::DivideModTOp op);
  Value pointwise(Value lhs, Value rhs, StringRef kind);
  Value reduce(Value value, PolyType type);
  Value scale(Value value, uint64_t scalar);
  Value splat(PolyType type, uint64_t scalar);
  Value factors(TemplateType type,
                std::optional<uint64_t> scalar = std::nullopt);

  func::FuncOp source;
  OpBuilder builder;
  const TargetConfig &target;
  Location loc;
  int64_t node = -1;
  llvm::DenseMap<Value, Limbs> values;
  llvm::DenseMap<Value, int64_t> nodes;
  llvm::DenseMap<std::pair<Type, uint64_t>, Value> templates;
  llvm::DenseMap<std::pair<Type, uint64_t>, Value> constants;
};

LogicalResult Selection::lowerInputs() {
  llvm::StringSet<> names;
  for (BlockArgument arg : source.getArguments()) {
    auto type = cast<poly::RnsType>(arg.getType());
    unsigned index = arg.getArgNumber();
    if (type.getBasis().size() == 1 &&
        !source.getArgAttr(index, "hpupoly.port"))
      names.insert(
          source.getArgAttrOfType<StringAttr>(index, "hpupoly.bind_name")
              .getValue());
  }
  for (BlockArgument arg : source.getArguments()) {
    auto type = cast<poly::RnsType>(arg.getType());
    auto lowered = lowerTypes(source, type, arg.getLoc());
    if (failed(lowered))
      return failure();
    unsigned index = arg.getArgNumber();
    auto name = source.getArgAttrOfType<StringAttr>(index, "hpupoly.bind_name");
    auto scheme =
        source.getArgAttrOfType<DictionaryAttr>(index, "hpupoly.port");
    for (auto [position, limb] : llvm::enumerate(type.getBasis())) {
      auto port = limbPort(builder, names, name.getValue(), limb, position,
                           type.getBasis().size(), scheme);
      values[arg].push_back(InputOp::create(
          builder, arg.getLoc(), (*lowered)[position],
          builder.getStringAttr(port.name), type.getRingRef().getAttr(),
          builder.getI64IntegerAttr(limb), port.info));
    }
  }
  return success();
}

LogicalResult Selection::lowerOutputs(func::ReturnOp ret) {
  llvm::StringSet<> names;
  for (auto [index, value] : llvm::enumerate(ret.getOperands())) {
    auto type = cast<poly::RnsType>(value.getType());
    if (type.getBasis().size() == 1 &&
        !source.getResultAttr(index, "hpupoly.port"))
      names.insert(
          source.getResultAttrOfType<StringAttr>(index, "hpupoly.export_name")
              .getValue());
  }
  for (auto [index, value] : llvm::enumerate(ret.getOperands())) {
    auto type = cast<poly::RnsType>(value.getType());
    auto name =
        source.getResultAttrOfType<StringAttr>(index, "hpupoly.export_name");
    auto scheme =
        source.getResultAttrOfType<DictionaryAttr>(index, "hpupoly.port");
    for (auto [position, limb] : llvm::enumerate(type.getBasis())) {
      auto port = limbPort(builder, names, name.getValue(), limb, position,
                           type.getBasis().size(), scheme);
      ExportOp::create(builder, ret.getLoc(), values[value][position],
                       builder.getStringAttr(port.name),
                       type.getRingRef().getAttr(),
                       builder.getI64IntegerAttr(limb),
                       builder.getI64IntegerAttr(
                           value.getDefiningOp() ? nodes.lookup(value) : -1),
                       port.info);
    }
  }
  func::ReturnOp::create(builder, ret.getLoc());
  return success();
}

Value Selection::factors(TemplateType type, std::optional<uint64_t> scalar) {
  auto &value = templates[{type, scalar.value_or(0)}];
  if (!value)
    value = FactorsOp::create(builder, loc, type,
                              scalar ? builder.getI64IntegerAttr(*scalar)
                                     : IntegerAttr());
  return value;
}

FailureOr<Value> Selection::applyFactors(Value input, Value table,
                                         Opcode opcode) {
  auto type = cast<PolyType>(input.getType());
  auto result =
      transformResult(type, cast<TemplateType>(table.getType()), opcode);
  if (!result)
    return emitError(loc, "HPU instruction selection: ")
           << llvm::toString(result.takeError());
  switch (opcode) {
  case Opcode::MulOnline:
    return MulOnlineOp::create(builder, loc, *result, input, table, node)
        .getResult();
  case Opcode::Ntt:
    return NttStageOp::create(builder, loc, *result, input, table, node)
        .getResult();
  case Opcode::Intt:
    return InttStageOp::create(builder, loc, *result, input, table, node)
        .getResult();
  default:
    llvm_unreachable("not a transform instruction");
  }
}

FailureOr<Value> Selection::transform(Value input, bool inverse) {
  Ring ring = asRing(cast<PolyType>(input.getType()));
  auto apply = [&](FactorKind kind, int64_t stage, Opcode opcode) {
    auto type =
        TemplateType::get(builder.getContext(), ring.degree, ring.modulus,
                          ring.root, factorKindName(kind), stage);
    auto value = applyFactors(input, factors(type), opcode);
    if (failed(value))
      return failure();
    input = *value;
    return success();
  };
  if (!inverse && failed(apply(FactorKind::Pre, -1, Opcode::MulOnline)))
    return failure();
  for (unsigned stage = 0; stage < llvm::Log2_32(ring.degree); ++stage)
    if (failed(apply(inverse ? FactorKind::Inverse : FactorKind::Forward, stage,
                     inverse ? Opcode::Intt : Opcode::Ntt)))
      return failure();
  if (inverse && failed(apply(FactorKind::Post, -1, Opcode::MulOnline)))
    return failure();
  return input;
}

Value Selection::pointwise(Value lhs, Value rhs, StringRef kind) {
  return PointwiseOp::create(builder, loc, lhs.getType(), lhs, rhs, kind, node);
}

Value Selection::reduce(Value value, PolyType type) {
  if (value.getType() == type)
    return value;
  return ReduceOp::create(builder, loc, type, value, node);
}

Value Selection::splat(PolyType type, uint64_t scalar) {
  auto &value = constants[{type, scalar}];
  if (!value)
    value = SplatOp::create(builder, loc, type, scalar);
  return value;
}

Value Selection::scale(Value value, uint64_t scalar) {
  if (scalar == 1)
    return value;
  auto type = cast<PolyType>(value.getType());
  if (!scalar)
    return splat(type, 0);
  auto table =
      TemplateType::get(builder.getContext(), type.getDegree(),
                        type.getModulus(), type.getRoot(), "scale", -1);
  return MulOnlineOp::create(builder, loc, type, value, factors(table, scalar),
                             node);
}

size_t positionOf(ArrayRef<int64_t> basis, int64_t limb) {
  return llvm::find(basis, limb) - basis.begin();
}

Limbs Selection::extend(poly::ExtendBasisOp op, ArrayRef<PolyType> types) {
  auto from = op.getInput().getType().getBasis();
  auto to = op.getResult().getType().getBasis();
  const Limbs &inputs = values[op.getInput()];
  SmallVector<int64_t> moduli;
  for (Value limb : inputs)
    moduli.push_back(cast<PolyType>(limb.getType()).getModulus());
  llvm::APInt product = modulusProduct(moduli);
  SmallVector<llvm::APInt> hats;
  Limbs normalized;
  for (auto [index, q] : llvm::enumerate(moduli)) {
    hats.push_back(product.udiv(q));
    normalized.push_back(
        scale(inputs[index], inverseMod(hats.back().urem(q), q)));
  }

  Limbs result;
  for (auto [index, limb] : llvm::enumerate(to)) {
    size_t existing = positionOf(from, limb);
    if (existing != from.size()) {
      result.push_back(inputs[existing]);
      continue;
    }
    auto type = types[index];
    Value sum;
    for (auto [i, input] : llvm::enumerate(normalized)) {
      Value term = scale(reduce(input, type), hats[i].urem(type.getModulus()));
      sum = sum ? pointwise(sum, term, "add") : term;
    }
    result.push_back(sum);
  }
  return result;
}

Limbs Selection::divide(poly::DivideRoundOp op) {
  auto from = op.getInput().getType().getBasis();
  auto to = op.getResult().getType().getBasis();
  Limbs working = values[op.getInput()];
  SmallVector<int64_t> moduli;
  SmallVector<size_t> dropped;
  for (auto [index, limb] : llvm::enumerate(from))
    if (!llvm::is_contained(to, limb)) {
      dropped.push_back(index);
      moduli.push_back(cast<PolyType>(working[index].getType()).getModulus());
    }

  // Add floor(D/2) once, then eliminate each divisor prime by exact Euclidean
  // division. Repeated floors equal floor((x + floor(D/2)) / D).
  llvm::APInt half = modulusProduct(moduli).lshr(1);
  for (Value &value : working) {
    auto type = cast<PolyType>(value.getType());
    uint64_t correction = half.urem(type.getModulus());
    if (correction)
      value = pointwise(value, splat(type, correction), "add");
  }
  for (size_t drop : llvm::reverse(dropped)) {
    Value residue = working[drop];
    uint64_t modulus = cast<PolyType>(residue.getType()).getModulus();
    working[drop] = {};
    for (Value &kept : working) {
      if (!kept)
        continue;
      auto type = cast<PolyType>(kept.getType());
      Value difference = pointwise(kept, reduce(residue, type), "sub");
      kept = scale(difference, inverseMod(modulus, type.getModulus()));
    }
  }
  Limbs result;
  for (int64_t limb : to)
    result.push_back(working[positionOf(from, limb)]);
  return result;
}

FailureOr<Limbs> Selection::divideModT(poly::DivideModTOp op) {
  auto from = op.getInput().getType().getBasis();
  auto to = op.getResult().getType().getBasis();
  if (from.size() != to.size() + 1)
    return op.emitOpError(
        "HPU divide_mod_t requires exactly one dropped modulus");

  const auto &input = values[op.getInput()];
  auto dropped = llvm::find_if(
      from, [&](int64_t limb) { return !llvm::is_contained(to, limb); });
  Value residue = input[dropped - from.begin()];
  auto droppedType = cast<PolyType>(residue.getType());
  uint64_t divisor = droppedType.getModulus();
  int64_t t = op.getTAttr().getInt();
  auto error = [&] {
    return op.emitOpError("cannot represent plaintext modulus t: ");
  };
  auto plaintext = PolyType::getChecked(
      llvm::function_ref<InFlightDiagnostic()>(error), builder.getContext(),
      droppedType.getDegree(), t, int64_t(0), StringRef("coeff_br"), int64_t(0));
  if (!plaintext)
    return failure();

  // The canonical u in [0, t) makes r + divisor*u divisible by t.
  // The quotient is (x - r) / divisor - u in each retained limb.
  Value u = scale(reduce(residue, plaintext), t - inverseMod(divisor, t));
  Limbs result;
  for (int64_t limb : to) {
    Value kept = input[positionOf(from, limb)];
    auto type = cast<PolyType>(kept.getType());
    Value difference = pointwise(kept, reduce(residue, type), "sub");
    Value quotient = scale(difference, inverseMod(divisor, type.getModulus()));
    result.push_back(pointwise(quotient, reduce(u, type), "sub"));
  }
  return result;
}

FailureOr<Limbs> Selection::lower(Operation &op) {
  auto type = cast<poly::RnsType>(op.getResult(0).getType());
  auto expected = lowerTypes(&op, type, op.getLoc());
  if (failed(expected))
    return failure();
  if (isa<poly::NttOp, poly::InttOp, poly::ExtendBasisOp, poly::DivideRoundOp,
          poly::DivideModTOp>(op) &&
      !target.onlinePmul)
    return op.emitOpError(
        "HPU instruction selection needs target online_pmul=true for ABI 4");

  Limbs result;
  if (auto select = dyn_cast<poly::SelectLimbsOp>(op)) {
    auto from = select.getInput().getType().getBasis();
    for (auto limb : type.getBasis())
      result.push_back(values[select.getInput()][positionOf(from, limb)]);
  } else if (auto assemble = dyn_cast<poly::AssembleOp>(op)) {
    for (Value limb : assemble.getLimbs())
      result.push_back(values[limb].front());
  } else if (isa<poly::NttOp, poly::InttOp>(op)) {
    for (Value limb : values[op.getOperand(0)]) {
      auto selected = transform(limb, isa<poly::InttOp>(op));
      if (failed(selected))
        return failure();
      result.push_back(*selected);
    }
  } else if (isa<poly::AddOp, poly::SubOp, poly::MulPointwiseOp>(op)) {
    StringRef kind = isa<poly::AddOp>(op)   ? "add"
                     : isa<poly::SubOp>(op) ? "sub"
                                            : "mul";
    for (auto [lhs, rhs] :
         llvm::zip_equal(values[op.getOperand(0)], values[op.getOperand(1)]))
      result.push_back(pointwise(lhs, rhs, kind));
  } else if (auto extension = dyn_cast<poly::ExtendBasisOp>(op)) {
    if (extension.getMode() != "unreduced_crt")
      return op.emitOpError("HPU instruction selection requires unreduced_crt "
                            "for basis extension");
    result = extend(extension, *expected);
  } else if (auto rounded = dyn_cast<poly::DivideRoundOp>(op)) {
    result = divide(rounded);
  } else if (auto modT = dyn_cast<poly::DivideModTOp>(op)) {
    auto reduced = divideModT(modT);
    if (failed(reduced))
      return failure();
    result = std::move(*reduced);
  } else {
    return op.emitOpError(
        "HPU instruction selection has no lowering for this operation");
  }
  for (auto [value, expectedType] : llvm::zip_equal(result, *expected))
    if (value.getType() != expectedType)
      return op.emitOpError(
          "HPU instruction selection produced the wrong limb layout");
  return result;
}

LogicalResult Selection::run() {
  if (failed(lowerInputs()))
    return failure();
  Block &block = source.getBody().front();
  auto ret = cast<func::ReturnOp>(block.getTerminator());
  llvm::DenseSet<Value> live(ret.operand_begin(), ret.operand_end());
  for (Operation &op : llvm::reverse(block.without_terminator()))
    if (op.getNumResults() && live.contains(op.getResult(0)))
      live.insert(op.operand_begin(), op.operand_end());

  for (auto [index, op] : llvm::enumerate(block.without_terminator())) {
    if (isa<poly::CkksNodeOp>(op))
      continue;
    if (!op.getNumResults())
      return op.emitOpError(
          "expected polynomial result during instruction selection");
    Value value = op.getResult(0);
    if (!live.contains(value))
      continue;
    loc = op.getLoc();
    node = index;
    if (auto origin = op.getAttr("hpupoly.node")) {
      auto id = dyn_cast<IntegerAttr>(origin);
      if (!id || !id.getType().isSignlessInteger(64) || id.getInt() < 0)
        return op.emitOpError("hpupoly.node must be a nonnegative i64");
      node = id.getInt();
    }
    auto result = lower(op);
    if (failed(result))
      return failure();
    nodes[value] = node;
    values[value] = std::move(*result);
  }
  return lowerOutputs(ret);
}

} // namespace

FailureOr<OwningOpRef<ModuleOp>>
selectInstructions(ModuleOp polyModule, const TargetConfig &target) {
  if (auto error = checkTarget(target))
    return polyModule.emitOpError() << llvm::toString(std::move(error));
  if (failed(mlir::verify(polyModule)) ||
      failed(hpu::verifyProgram(polyModule)))
    return failure();
  auto source = *polyModule.getOps<func::FuncOp>().begin();
  if (!isa<poly::RnsType>(source.getResultTypes().front()))
    return source.emitOpError(
        "HPU instruction selection requires an hpupoly entry");

  auto *ctx = source.getContext();
  ctx->getOrLoadDialect<HpuTargetDialect>();
  OwningOpRef<ModuleOp> selected = ModuleOp::create(polyModule.getLoc());
  (*selected)->setAttr("hpu.target", targetAttr(ctx, target));
  OpBuilder builder(ctx);
  builder.setInsertionPointToEnd(selected->getBody());
  auto entry = func::FuncOp::create(builder, source.getLoc(), source.getName(),
                                    builder.getFunctionType({}, {}));
  if (failed(Selection(source, entry, target).run()) ||
      failed(checkStage(*selected, false)) || failed(mlir::verify(*selected)))
    return failure();
  return selected;
}

} // namespace hpu::target
