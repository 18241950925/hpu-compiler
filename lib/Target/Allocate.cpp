#include "Pipeline.h"

#include "Banks.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/bit.h"

#include <map>
#include <tuple>

using namespace mlir;

namespace hpu::target {
namespace {

constexpr unsigned modulusSlot = 0;
constexpr unsigned parameterSlot = 2;
constexpr unsigned noSlot = objectCount;

struct LiveValue {
  unsigned uses = 0;
  unsigned slot = noSlot;
  BufferOp backing;
};

class Planner {
public:
  Planner(ModuleOp parent, func::FuncOp entry, const TargetConfig &target)
      : entry(entry), builder(parent.getContext()), target(target),
        banks(target.modTableLines) {
    builder.setInsertionPointToStart(&entry.getBody().front());
  }

  LogicalResult run(func::FuncOp program);

private:
  FailureOr<BufferOp> buffer(Location loc, BufferKind kind, unsigned lines,
                             llvm::ArrayRef<uint32_t> data = {},
                             Type storedType = {});
  void binding(Location loc, BufferOp storage, StringRef name, StringRef ring,
               int64_t limb, PolyType type, DictionaryAttr port);
  LogicalResult prepare(func::FuncOp program);
  LogicalResult emit(Operation *source, int64_t node, Instruction inst,
                     BufferOp storage = {}, llvm::ArrayRef<unsigned> pins = {},
                     PolyType residueType = {});
  LogicalResult spill(Operation *source, int64_t node, unsigned slot);
  unsigned victim(llvm::ArrayRef<unsigned> pins) const;
  FailureOr<unsigned> freeSlot(Operation *source, int64_t node,
                               llvm::ArrayRef<unsigned> pins);
  FailureOr<unsigned> resident(Operation *source, int64_t node, Value value,
                               llvm::ArrayRef<unsigned> pins = {});
  LogicalResult consume(Operation *source, int64_t node, Value value);
  LogicalResult finishValue(Operation *source, int64_t node, Value value);
  LogicalResult selectModulus(Operation *source, int64_t node, PolyType type);
  LogicalResult loadFactors(Operation *source, int64_t node, Value value);
  FailureOr<BufferOp> makeFactors(Operation *source, FactorsOp op);
  LogicalResult transform(Operation *source, int64_t node, Opcode opcode);
  LogicalResult reduce(ReduceOp op);
  LogicalResult pointwise(PointwiseOp op);
  LogicalResult exportValue(ExportOp op);
  void assign(Value result, unsigned slot);

  func::FuncOp entry;
  OpBuilder builder;
  const TargetConfig &target;
  Banks banks;
  unsigned nextLine = 0;
  unsigned nextBuffer = 0;
  bool loadedData = false;
  llvm::DenseMap<Value, LiveValue> live;
  std::array<Value, objectCount> owners{};
  SmallVector<BufferOp> freeScratch;
  // Keep DenseMap's sentinel keys outside the supported u32 modulus range.
  llvm::MapVector<uint64_t, unsigned> modIds;
  std::optional<unsigned> activeModulus;
  BufferOp modulusBuffer;
  llvm::DenseMap<std::pair<TemplateType, int64_t>, BufferOp> parameters;
  std::map<std::tuple<uint32_t, uint32_t, uint32_t>, NttTemplates> tables;
  BufferOp loadedFactors;
  llvm::DenseMap<Value, BufferOp> exports;
  llvm::StringSet<> exportNames;
};

FailureOr<BufferOp> Planner::buffer(Location loc, BufferKind kind,
                                    unsigned lines,
                                    llvm::ArrayRef<uint32_t> data,
                                    Type storedType) {
  if (lines > target.ddrLines - nextLine)
    return emitError(loc) << "HPU resource planning needs " << lines << " more "
                          << bufferKindName(kind) << " DDR lines at offset "
                          << nextLine << " in a " << target.ddrLines
                          << "-line window";
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(entry);
  std::string name = "b" + std::to_string(nextBuffer++);
  DenseI32ArrayAttr payload;
  if (!data.empty()) {
    SmallVector<int32_t> words;
    words.reserve(data.size());
    for (uint32_t word : data)
      words.push_back(llvm::bit_cast<int32_t>(word));
    payload = builder.getDenseI32ArrayAttr(words);
  }
  auto storage = BufferOp::create(
      builder, loc, builder.getStringAttr(name),
      builder.getStringAttr(bufferKindName(kind)),
      builder.getI64IntegerAttr(nextLine), builder.getI64IntegerAttr(lines),
      payload,
      kind == BufferKind::Template ? TypeAttr::get(storedType) : TypeAttr(),
      kind == BufferKind::Constant ? TypeAttr::get(storedType) : TypeAttr());
  nextLine += lines;
  return storage;
}

void Planner::binding(Location loc, BufferOp storage, StringRef name,
                      StringRef ring, int64_t limb, PolyType type,
                      DictionaryAttr port) {
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(entry);
  BindingOp::create(builder, loc, builder.getStringAttr(name),
                    builder.getStringAttr(ring),
                    builder.getI64IntegerAttr(limb), storage.getKindAttr(),
                    FlatSymbolRefAttr::get(storage.getSymNameAttr()),
                    TypeAttr::get(type), port);
}

LogicalResult Planner::prepare(func::FuncOp program) {
  for (Operation &op : program.getBody().front().without_terminator()) {
    for (Value result : op.getResults()) {
      auto type = dyn_cast<PolyType>(result.getType());
      if (!type)
        continue;
      live[result].uses = std::distance(result.use_begin(), result.use_end());
      if (!isa<InputOp, SplatOp>(op))
        modIds.try_emplace(type.getModulus(), modIds.size());
    }
  }
  if (!modIds.empty()) {
    unsigned lines = llvm::divideCeil(modIds.size(), 16);
    if (lines > target.modTableLines)
      return program.emitOpError(
          "HPU resource planning: modulus table exceeds reserved lines");
    std::vector<uint32_t> records(lines * wordsPerLine, 0);
    for (auto [q, id] : modIds) {
      auto modulus = uint32_t(q);
      uint64_t mu = barrettMu(modulus);
      records[4 * id] = modulus;
      records[4 * id + 1] = uint32_t(mu);
      records[4 * id + 2] = uint32_t(mu >> 32);
    }
    auto storage =
        buffer(program.getLoc(), BufferKind::ModulusTable, lines, records);
    if (failed(storage))
      return failure();
    modulusBuffer = *storage;
    Instruction load{Opcode::Load, modulusSlot};
    load.mask = 0x20;
    load.modOrRel = true;
    if (failed(emit(program, -1, load, modulusBuffer)))
      return failure();
  }
  llvm::StringSet<> names;
  for (auto input : program.getOps<InputOp>()) {
    if (!names.insert(input.getName()).second)
      return input.emitOpError("duplicate input binding name");
    auto type = input.getResult().getType();
    auto storage = buffer(input.getLoc(), BufferKind::Input,
                          type.getDegree() / wordsPerLine);
    if (failed(storage))
      return failure();
    live[input.getResult()].backing = *storage;
    binding(input.getLoc(), *storage, input.getName(), input.getRing(),
            input.getLimbAttr().getInt(), type, input.getPortAttr());
  }
  for (auto splat : program.getOps<SplatOp>()) {
    auto &info = live[splat.getResult()];
    if (!info.uses)
      continue;
    auto type = splat.getResult().getType();
    std::vector<uint32_t> data(type.getDegree(), splat.getResidue());
    auto storage = buffer(splat.getLoc(), BufferKind::Constant,
                          type.getDegree() / wordsPerLine, data, type);
    if (failed(storage))
      return failure();
    info.backing = *storage;
  }
  return success();
}

unsigned Planner::victim(llvm::ArrayRef<unsigned> pins) const {
  unsigned dirty = noSlot;
  for (unsigned slot = 0; slot < objectCount; ++slot) {
    if (!owners[slot] || llvm::is_contained(pins, slot))
      continue;
    if (live.find(owners[slot])->second.backing)
      return slot;
    if (dirty == noSlot)
      dirty = slot;
  }
  return dirty;
}

LogicalResult Planner::spill(Operation *source, int64_t node, unsigned slot) {
  LiveValue &info = live[owners[slot]];
  if (!info.backing) {
    unsigned lines = banks.lookup(slot)->lines;
    auto free = llvm::find_if(
        freeScratch, [lines](BufferOp b) { return b.getLines() == lines; });
    if (free != freeScratch.end()) {
      info.backing = *free;
      freeScratch.erase(free);
    } else {
      auto scratch = buffer(source->getLoc(), BufferKind::Scratch, lines);
      if (failed(scratch))
        return failure();
      info.backing = *scratch;
    }
    Instruction store{Opcode::Store, slot};
    store.modOrRel = true;
    if (failed(emit(source, node, store, info.backing)))
      return failure();
  } else if (failed(emit(source, node, {Opcode::Free, slot}))) {
    return failure();
  }
  info.slot = noSlot;
  owners[slot] = {};
  return success();
}

LogicalResult Planner::emit(Operation *source, int64_t node, Instruction inst,
                            BufferOp storage, llvm::ArrayRef<unsigned> pins,
                            PolyType residueType) {
  auto attempt = [&] {
    return banks.apply(inst, storage ? storage.getLines() : 0);
  };
  while (auto error = attempt()) {
    std::string reason = llvm::toString(std::move(error));
    unsigned evict = pins.empty() ? noSlot : victim(pins);
    if (evict == noSlot)
      return source->emitOpError("HPU resource planning: ") << reason;
    if (failed(spill(source, node, evict)))
      return failure();
  }
  CommandOp::create(builder, source->getLoc(),
                    builder.getStringAttr(opcodeName(inst.opcode)),
                    builder.getDenseI64ArrayAttr(instructionArgs(inst)),
                    builder.getI64IntegerAttr(node),
                    storage ? FlatSymbolRefAttr::get(storage.getSymNameAttr())
                            : FlatSymbolRefAttr(),
                    residueType ? TypeAttr::get(residueType) : TypeAttr());
  return success();
}

FailureOr<unsigned> Planner::freeSlot(Operation *source, int64_t node,
                                      llvm::ArrayRef<unsigned> pins) {
  for (unsigned slot = 0; slot < objectCount; ++slot)
    if (slot != modulusSlot && slot != parameterSlot && !banks.lookup(slot))
      return slot;
  unsigned slot = victim(pins);
  if (slot == noSlot)
    return source->emitOpError("HPU resource planning: no free object slot");
  if (failed(spill(source, node, slot)))
    return failure();
  return slot;
}

FailureOr<unsigned> Planner::resident(Operation *source, int64_t node,
                                      Value value,
                                      llvm::ArrayRef<unsigned> pins) {
  auto &info = live[value];
  if (info.slot != noSlot)
    return info.slot;
  if (!info.backing)
    return source->emitOpError(
        "HPU resource planning: value has no reload backing");
  auto slot = freeSlot(source, node, pins);
  if (failed(slot))
    return failure();
  Instruction load{Opcode::Load, *slot};
  if (!loadedData)
    load.mask = 1;
  SmallVector<unsigned> protectedSlots(pins.begin(), pins.end());
  protectedSlots.push_back(*slot);
  if (failed(emit(source, node, load, info.backing, protectedSlots)))
    return failure();
  loadedData = true;
  assign(value, *slot);
  return *slot;
}

void Planner::assign(Value result, unsigned slot) {
  if (Value old = owners[slot])
    live[old].slot = noSlot;
  live[result].slot = slot;
  owners[slot] = result;
}

LogicalResult Planner::consume(Operation *source, int64_t node, Value value) {
  --live[value].uses;
  return finishValue(source, node, value);
}

LogicalResult Planner::finishValue(Operation *source, int64_t node,
                                   Value value) {
  auto &info = live[value];
  if (info.uses)
    return success();
  if (info.slot != noSlot) {
    if (failed(emit(source, node, {Opcode::Free, info.slot})))
      return failure();
    owners[info.slot] = {};
    info.slot = noSlot;
  }
  if (info.backing && info.backing.getKind() == "scratch")
    freeScratch.push_back(info.backing);
  info.backing = {};
  return success();
}

LogicalResult Planner::selectModulus(Operation *source, int64_t node,
                                     PolyType type) {
  unsigned modId = modIds.lookup(type.getModulus());
  if (activeModulus == modId)
    return success();
  Instruction select{Opcode::ModLd};
  select.index = modId;
  if (failed(emit(source, node, select)))
    return failure();
  activeModulus = modId;
  return success();
}

FailureOr<BufferOp> Planner::makeFactors(Operation *source, FactorsOp op) {
  auto type = op.getResult().getType();
  if (auto scalar = op.getScalarAttr()) {
    NttTemplates::Payload payload;
    payload.fill(1);
    std::fill_n(payload.begin(), wordsPerLine, uint32_t(scalar.getInt()));
    return buffer(source->getLoc(), BufferKind::Template, templateLines,
                  payload, type);
  }
  Ring ring = asRing(type);
  auto key = std::make_tuple(ring.degree, ring.modulus, ring.root);
  auto existing = tables.find(key);
  if (existing == tables.end()) {
    auto built = makeNttTemplates(ring);
    if (!built)
      return source->emitOpError("HPU template generation: ")
             << llvm::toString(built.takeError());
    existing = tables.emplace(key, std::move(*built)).first;
  }
  const auto &set = existing->second;
  const NttTemplates::Payload *payload;
  switch (*parseFactorKind(type.getKind())) {
  case FactorKind::Pre:
    payload = &set.pre;
    break;
  case FactorKind::Post:
    payload = &set.post;
    break;
  case FactorKind::Forward:
    payload = &set.forward[type.getStage()];
    break;
  case FactorKind::Inverse:
    payload = &set.inverse[type.getStage()];
    break;
  default:
    llvm_unreachable("invalid factor kind");
  }
  return buffer(source->getLoc(), BufferKind::Template, templateLines, *payload,
                type);
}

LogicalResult Planner::loadFactors(Operation *source, int64_t node,
                                   Value value) {
  auto op = value.getDefiningOp<FactorsOp>();
  auto scalar = op.getScalarAttr();
  BufferOp &storage =
      parameters[{op.getResult().getType(), scalar ? scalar.getInt() : -1}];
  if (!storage) {
    auto allocated = makeFactors(source, op);
    if (failed(allocated))
      return failure();
    storage = *allocated;
  }
  if (storage == loadedFactors)
    return success();
  Instruction load{Opcode::Load, parameterSlot};
  load.mask = 0x20;
  load.cp = true;
  if (failed(emit(source, node, load, storage)))
    return failure();
  loadedFactors = storage;
  return success();
}

LogicalResult Planner::transform(Operation *op, int64_t node, Opcode opcode) {
  if (opcode == Opcode::MulOnline && !target.onlinePmul)
    return op->emitOpError("target does not support online PMUL");
  Value input = op->getOperand(0), factors = op->getOperand(1),
        result = op->getResult(0);
  if (failed(selectModulus(op, node, cast<PolyType>(input.getType()))))
    return failure();
  auto src = resident(op, node, input);
  if (failed(src) || failed(loadFactors(op, node, factors)))
    return failure();

  unsigned dst = *src;
  bool sameSlot = opcode != Opcode::MulOnline;
  if (live[input].uses > 1) {
    auto slot = freeSlot(op, node, {*src});
    if (failed(slot))
      return failure();
    dst = *slot;
    if (sameSlot &&
        failed(emit(op, node, {Opcode::Copy, dst, *src}, {}, {*src, dst})))
      return failure();
  }

  Instruction inst{opcode, dst, *src, parameterSlot};
  if (sameSlot)
    inst.index = cast<TemplateType>(factors.getType()).getStage();
  if (failed(emit(op, node, inst, {}, {*src, dst})))
    return failure();
  assign(result, dst);
  if (failed(consume(op, node, input)))
    return failure();
  return finishValue(op, node, result);
}

LogicalResult Planner::reduce(ReduceOp op) {
  int64_t node = op.getNodeAttr().getInt();
  auto result = op.getResult(), input = op.getInput();
  auto type = result.getType();
  if (failed(selectModulus(op, node, type)))
    return failure();
  auto src = resident(op, node, input);
  if (failed(src))
    return failure();
  unsigned dst = *src;
  if (live[input].uses > 1) {
    auto slot = freeSlot(op, node, {*src});
    if (failed(slot))
      return failure();
    dst = *slot;
  }
  if (failed(emit(op, node, {Opcode::Copy, dst, *src}, {}, {*src, dst}, type)))
    return failure();
  assign(result, dst);
  if (failed(consume(op, node, input)))
    return failure();
  return finishValue(op, node, result);
}

LogicalResult Planner::pointwise(PointwiseOp op) {
  int64_t node = op.getNodeAttr().getInt();
  Value lhs = op.getLhs(), rhs = op.getRhs(), result = op.getResult();
  if (failed(selectModulus(op, node, op.getResult().getType())))
    return failure();
  auto left = resident(op, node, lhs);
  if (failed(left))
    return failure();
  auto right = resident(op, node, rhs, {*left});
  if (failed(right))
    return failure();
  unsigned dst;
  if (live[lhs].uses == (lhs == rhs ? 2u : 1u)) {
    dst = *left;
  } else if (live[rhs].uses == 1) {
    dst = *right;
  } else {
    auto slot = freeSlot(op, node, {*left, *right});
    if (failed(slot))
      return failure();
    dst = *slot;
  }
  Instruction inst{*pointwiseOpcode(op.getKind()), dst, *left, *right};
  if (failed(emit(op, node, inst, {}, {*left, *right, dst})))
    return failure();
  assign(result, dst);
  if (failed(consume(op, node, lhs)) || failed(consume(op, node, rhs)))
    return failure();
  return finishValue(op, node, result);
}

LogicalResult Planner::exportValue(ExportOp op) {
  if (!exportNames.insert(op.getName()).second)
    return op.emitOpError("duplicate export binding name");
  int64_t node = op.getNodeAttr().getInt();
  Value value = op.getInput();
  auto type = op.getInput().getType();
  auto &storage = exports[value];
  if (!storage) {
    auto allocated = buffer(op.getLoc(), BufferKind::Output,
                            type.getDegree() / wordsPerLine);
    if (failed(allocated))
      return failure();
    storage = *allocated;
    auto slot = resident(op, node, value);
    if (failed(slot))
      return failure();
    Instruction store{Opcode::Store, *slot};
    store.modOrRel = live[value].uses == 1;
    if (failed(emit(op, node, store, storage)))
      return failure();
    if (store.modOrRel) {
      owners[*slot] = {};
      live[value].slot = noSlot;
    }
  }
  binding(op.getLoc(), storage, op.getName(), op.getRing(),
          op.getLimbAttr().getInt(), type, op.getPortAttr());
  return consume(op, node, value);
}

LogicalResult Planner::run(func::FuncOp program) {
  if (failed(prepare(program)))
    return failure();
  for (Operation &op : program.getBody().front().without_terminator()) {
    if (isa<InputOp, FactorsOp, SplatOp>(op))
      continue;
    if (auto point = dyn_cast<PointwiseOp>(op)) {
      if (failed(pointwise(point)))
        return failure();
    } else if (auto output = dyn_cast<ExportOp>(op)) {
      if (failed(exportValue(output)))
        return failure();
    } else if (auto reduction = dyn_cast<ReduceOp>(op)) {
      if (failed(reduce(reduction)))
        return failure();
    } else if (isa<MulOnlineOp, NttStageOp, InttStageOp>(op)) {
      Opcode opcode = isa<MulOnlineOp>(op)  ? Opcode::MulOnline
                      : isa<NttStageOp>(op) ? Opcode::Ntt
                                            : Opcode::Intt;
      if (failed(transform(&op, op.getAttrOfType<IntegerAttr>("node").getInt(),
                           opcode)))
        return failure();
    } else {
      return op.emitOpError("expected a virtual HPU operation");
    }
  }
  if (exports.empty())
    return program.emitOpError("HPU resource planning requires an export");
  auto *ret = program.getBody().front().getTerminator();
  if ((loadedFactors && failed(emit(ret, -1, {Opcode::Free, parameterSlot}))) ||
      (modulusBuffer && failed(emit(ret, -1, {Opcode::Free, modulusSlot}))) ||
      failed(emit(ret, -1, {Opcode::Sync})))
    return failure();
  func::ReturnOp::create(builder, ret->getLoc());
  return success();
}

} // namespace

FailureOr<OwningOpRef<ModuleOp>> allocateObjects(ModuleOp virtualIR) {
  if (failed(mlir::verify(virtualIR)) || failed(checkStage(virtualIR, false)))
    return failure();
  auto target = readTarget(virtualIR);
  auto program = getEntry(virtualIR);
  if (failed(target) || failed(program))
    return failure();
  if (!llvm::hasSingleElement(virtualIR.getBody()->getOperations()))
    return virtualIR.emitOpError(
        "expected only the virtual HPU entry at module scope");
  OwningOpRef<ModuleOp> allocated = ModuleOp::create(virtualIR.getLoc());
  (*allocated)
      ->setAttr("hpu.target", targetAttr(virtualIR.getContext(), *target));
  OpBuilder builder(virtualIR.getContext());
  builder.setInsertionPointToEnd(allocated->getBody());
  auto entry =
      func::FuncOp::create(builder, (*program).getLoc(), (*program).getName(),
                           builder.getFunctionType({}, {}));
  entry.addEntryBlock();
  if (failed(Planner(*allocated, entry, *target).run(*program)) ||
      failed(checkStage(*allocated, true)) || failed(mlir::verify(*allocated)))
    return failure();
  return allocated;
}

} // namespace hpu::target
