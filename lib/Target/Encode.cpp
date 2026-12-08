#include "Pipeline.h"

#include "Banks.h"
#include "hpu/Dialect/Fhe/Fhe.h"
#include "hpu/IR/FheLowering.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/raw_ostream.h"

#include <limits>
#include <numeric>

using namespace mlir;

namespace hpu::target {

llvm::Expected<uint32_t> readModulus(llvm::ArrayRef<uint32_t> table,
                                     unsigned id) {
  size_t start = 4 * id;
  if (start + 4 > table.size())
    return llvm::createStringError("MOD_ID %u exceeds loaded modulus table",
                                   id);
  uint32_t q = table[start];
  uint64_t mu = table[start + 1] | (uint64_t(table[start + 2]) << 32);
  if (q < 65537 || table[start + 3] != 0 || mu != barrettMu(q))
    return llvm::createStringError(
        "MOD_ID %u has invalid q, Barrett mu or reserved words", id);
  return q;
}

namespace {

struct State {
  explicit State(const TargetConfig &target) : banks(target.modTableLines) {}

  std::array<Type, objectCount> types;
  Banks banks;
  std::optional<unsigned> tableSlot;
  std::optional<unsigned> tableBuffer;
  uint32_t modulus = 0;
  bool synced = false;
};

LogicalResult replay(CommandOp op, Instruction inst,
                     std::optional<unsigned> index, Executable &program,
                     llvm::ArrayRef<Type> declared,
                     MutableArrayRef<Type> memory, State &state) {
  auto fail = [&] {
    return op.emitOpError()
           << "HPU replay command " << program.instructions.size() << " (node "
           << op.getNodeAttr().getInt() << "): ";
  };
  state.synced = inst.opcode == Opcode::Sync;

  auto clearTable = [&] {
    if (state.tableSlot == inst.dst) {
      state.tableSlot.reset();
      state.tableBuffer.reset();
    }
  };

  if (inst.isDma()) {
    if (!index)
      return fail() << "cannot resolve DDR buffer " << op.getBufferAttr();
    const auto &buffer = program.buffers[*index];
    if (inst.opcode == Opcode::Load) {
      bool isTable = buffer.kind == BufferKind::ModulusTable;
      bool isTemplate = buffer.kind == BufferKind::Template;
      if (inst.modOrRel != isTable || inst.cp != isTemplate)
        return fail() << "DLOAD MOD/CP does not match buffer kind";
      if (!isTable && !memory[*index])
        return fail() << "DLOAD needs an initialized DDR buffer";
      if (auto error = state.banks.apply(inst, buffer.lines))
        return fail() << llvm::toString(std::move(error));
      clearTable();
      state.types[inst.dst] = memory[*index];
      if (isTable) {
        state.tableSlot = inst.dst;
        state.tableBuffer = *index;
      }
      ++program.resources.loads;
      program.resources.loadBytes += uint64_t(buffer.lines) * bytesPerLine;
      if (buffer.kind == BufferKind::Scratch)
        ++program.resources.reloads;
    } else {
      if (inst.cp || (buffer.kind != BufferKind::Output &&
                      buffer.kind != BufferKind::Scratch))
        return fail()
               << "DSTORE needs CP=0 and a writable output or scratch buffer";
      auto type = dyn_cast_if_present<PolyType>(state.types[inst.dst]);
      if (!type)
        return fail() << "DSTORE requires a live polynomial in p" << inst.dst;
      if (buffer.kind == BufferKind::Output &&
          (type != declared[*index] || memory[*index]))
        return fail()
               << "DSTORE differs from the output layout or rewrites an export";
      if (auto error = state.banks.apply(inst, buffer.lines))
        return fail() << llvm::toString(std::move(error));
      memory[*index] = type;
      if (inst.modOrRel)
        state.types[inst.dst] = {};
      ++program.resources.stores;
      program.resources.storeBytes += uint64_t(buffer.lines) * bytesPerLine;
      if (buffer.kind == BufferKind::Scratch)
        ++program.resources.spillStores;
    }
    program.dma.push_back({unsigned(program.instructions.size()), *index,
                           buffer.offset, buffer.lines, inst.dst, inst.mask,
                           inst.opcode == Opcode::Store, inst.modOrRel,
                           inst.cp});
    return success();
  }

  switch (inst.opcode) {
  case Opcode::ModLd: {
    if (!state.tableBuffer)
      return fail() << "PMODLD requires a resident modulus table";
    auto modulus =
        readModulus(program.buffers[*state.tableBuffer].data, inst.index);
    if (!modulus)
      return fail() << llvm::toString(modulus.takeError());
    state.modulus = *modulus;
    return success();
  }
  case Opcode::Sync:
    return success();
  case Opcode::Free:
    if (auto error = state.banks.apply(inst))
      return fail() << llvm::toString(std::move(error));
    clearTable();
    state.types[inst.dst] = {};
    return success();
  default:
    break;
  }

  bool stage = inst.opcode == Opcode::Ntt || inst.opcode == Opcode::Intt;
  unsigned src = stage ? inst.dst : inst.lhs;
  auto lhs = dyn_cast_if_present<PolyType>(state.types[src]);
  if (!lhs)
    return fail() << "expected a live polynomial in p" << src;
  PolyType result = lhs;
  if (auto residue = op.getResidueTypeAttr()) {
    result = cast<PolyType>(residue.getValue());
    if (!isCoefficientReduction(lhs, result))
      return fail() << "PMUL immediate reduction requires coefficient layouts "
                       "and matching degree";
  }
  if (result.getModulus() != state.modulus)
    return fail() << "active modulus " << state.modulus
                  << " differs from limb modulus " << result.getModulus()
                  << " in p" << src;

  if (stage || inst.opcode == Opcode::MulOnline) {
    if (inst.opcode == Opcode::MulOnline && !program.target.onlinePmul)
      return fail() << "target does not support online PMUL";
    auto factors = dyn_cast_if_present<TemplateType>(state.types[inst.rhs]);
    if (!factors || (stage && factors.getStage() != inst.index))
      return fail() << "expected a matching factor template in p" << inst.rhs;
    auto inferred = transformResult(lhs, factors, inst.opcode);
    if (!inferred)
      return fail() << llvm::toString(inferred.takeError());
    result = *inferred;
  } else if (inst.opcode != Opcode::Copy) {
    if (lhs != state.types[inst.rhs] || !isBoundary(lhs))
      return fail()
             << "pointwise arithmetic needs matching complete polynomials";
  }
  if (auto error = state.banks.apply(inst))
    return fail() << llvm::toString(std::move(error));
  state.types[inst.dst] = result;
  return success();
}

} // namespace

FailureOr<Executable> encodeCommands(ModuleOp allocatedIR) {
  if (failed(mlir::verify(allocatedIR)) ||
      failed(checkStage(allocatedIR, true)))
    return failure();
  auto target = readTarget(allocatedIR);
  auto entry = getEntry(allocatedIR);
  if (failed(target) || failed(entry))
    return failure();

  Executable program;
  program.target = *target;
  llvm::StringMap<unsigned> bufferIds;
  SmallVector<Type> declared;
  SmallVector<Type> memory;
  for (Operation &op : allocatedIR.getBody()->getOperations()) {
    auto storage = dyn_cast<BufferOp>(op);
    if (!storage) {
      if (isa<BindingOp, func::FuncOp>(op))
        continue;
      return op.emitOpError("expected a buffer, binding or allocated entry");
    }
    uint32_t offset = storage.getOffset(), lines = storage.getLines();
    if (offset > target->ddrLines || lines > target->ddrLines - offset)
      return storage.emitOpError("DDR span exceeds the configured window");
    bufferIds[storage.getSymName()] = program.buffers.size();
    BufferKind kind = *parseBufferKind(storage.getKind());
    Buffer buffer{storage.getSymName().str(), kind, offset, lines, {}};
    if (auto attr = storage.getDataAttr())
      buffer.data.assign(attr.asArrayRef().begin(), attr.asArrayRef().end());
    Type type;
    if (auto param = storage.getParameterTypeAttr()) {
      auto factors = cast<TemplateType>(param.getValue());
      bool stage = factors.getStage() >= 0;
      auto expanded = expandFactors(buffer.data, factors.getModulus(),
                                    factors.getDegree() / (stage ? 128 : 64));
      if (!expanded)
        return storage.emitOpError() << llvm::toString(expanded.takeError());
      if (stage && expanded->front() != 1)
        return storage.emitOpError("stage factor table must start at one");
      if (factors.getKind() == "scale" &&
          !llvm::all_of(*expanded,
                        [&](uint32_t x) { return x == expanded->front(); }))
        return storage.emitOpError(
            "scale factor table must expand to one scalar");
      type = factors;
    }
    if (auto valueType = storage.getValueTypeAttr()) {
      auto poly = cast<PolyType>(valueType.getValue());
      if (llvm::any_of(buffer.data,
                       [&](uint32_t x) { return x >= poly.getModulus(); }))
        return storage.emitOpError("constant contains a noncanonical residue");
      type = poly;
    }
    declared.push_back(type);
    memory.push_back(type);
    program.buffers.push_back(std::move(buffer));
  }

  SmallVector<unsigned> byOffset(program.buffers.size());
  std::iota(byOffset.begin(), byOffset.end(), 0);
  llvm::stable_sort(byOffset, [&](unsigned lhs, unsigned rhs) {
    return program.buffers[lhs].offset < program.buffers[rhs].offset;
  });
  for (unsigned index : byOffset) {
    const auto &buffer = program.buffers[index];
    if (buffer.offset < program.imageLines)
      return allocatedIR.emitOpError("overlapping DDR buffer @") << buffer.name;
    program.imageLines = buffer.offset + buffer.lines;
  }

  llvm::StringSet<> inputNames, outputNames;
  llvm::StringMap<unsigned> inputPositions, outputPositions;
  for (auto op : allocatedIR.getOps<BindingOp>()) {
    auto id = bufferIds.find(op.getBuffer());
    if (id == bufferIds.end())
      return op.emitOpError("cannot resolve binding buffer ") << op.getBuffer();
    unsigned index = id->second;
    const auto &buffer = program.buffers[index];
    auto type = cast<PolyType>(op.getValueType());
    bool input = op.getKind() == "input";
    auto &names = input ? inputNames : outputNames;
    if (!names.insert(op.getName()).second)
      return op.emitOpError("duplicate binding name ") << op.getName();
    if (op.getKind() != bufferKindName(buffer.kind) ||
        type.getDegree() / wordsPerLine != buffer.lines ||
        (declared[index] && (input || declared[index] != type)))
      return op.emitOpError(
          "binding kind, length or layout differs from the DDR allocation");
    declared[index] = type;
    if (input)
      memory[index] = type;
    Binding binding{op.getName().str(),
                    op.getRing().str(),
                    unsigned(op.getLimb()),
                    index,
                    uint32_t(type.getDegree()),
                    uint32_t(type.getModulus()),
                    uint32_t(type.getRoot()),
                    type.getLayout() == "ntt_physical",
                    op.getName().str(),
                    0,
                    {}};
    if (auto port = op.getPortAttr()) {
      auto polynomial = port.getAs<StringAttr>("polynomial");
      auto position = port.getAs<IntegerAttr>("position");
      if (!polynomial || polynomial.getValue().empty() || !position ||
          !position.getType().isSignlessInteger(64) || position.getInt() < 0 ||
          position.getInt() > std::numeric_limits<unsigned>::max())
        return op.emitOpError(
            "port requires a polynomial name and ordered limb position");
      binding.polynomial = polynomial.getValue().str();
      binding.position = position.getInt();
      if (auto scheme = port.getAs<DictionaryAttr>("scheme")) {
        for (auto field : scheme) {
          auto key = field.getName().getValue();
          auto value = field.getValue();
          if (auto str = dyn_cast<StringAttr>(value))
            binding.schemePort[key.str()] = str.getValue().str();
          else if (auto integer = dyn_cast<IntegerAttr>(value);
                   integer && integer.getType().isSignlessInteger(64))
            binding.schemePort[key.str()] = integer.getInt();
          else if (auto fp = dyn_cast<FloatAttr>(value);
                   fp && fp.getType().isF64() && fp.getValue().isFinite())
            binding.schemePort[key.str()] = fp.getValueAsDouble();
          else
            return op.emitOpError("invalid scheme port field ") << key;
        }
      }
    }
    auto &positions = input ? inputPositions : outputPositions;
    if (binding.position != positions[binding.polynomial]++)
      return op.emitOpError(
          "polynomial limb positions must be in order starting at zero");
    (input ? program.inputs : program.outputs).push_back(std::move(binding));
  }
  if (program.outputs.empty())
    return (*entry).emitOpError(
        "allocated HPU entry requires an exported result");
  for (auto [index, buffer] : llvm::enumerate(program.buffers))
    if (!declared[index] &&
        (buffer.kind == BufferKind::Input || buffer.kind == BufferKind::Output))
      return (*entry).emitOpError("missing binding for @") << buffer.name;

  State state(*target);
  for (Operation &op : (*entry).getBody().front().without_terminator()) {
    auto command = dyn_cast<CommandOp>(op);
    if (!command)
      return op.emitOpError("expected an allocated HPU command");
    auto instruction = parseInstruction(command.getOpcode(), command.getArgs());
    if (!instruction)
      return command.emitOpError() << llvm::toString(instruction.takeError());
    std::optional<unsigned> index;
    if (auto ref = command.getBufferAttr()) {
      auto it = bufferIds.find(ref.getValue());
      if (it != bufferIds.end())
        index = it->second;
    }
    if (failed(replay(command, *instruction, index, program, declared, memory,
                      state)))
      return failure();
    program.instructions.push_back(encode(*instruction));
    std::string location;
    llvm::raw_string_ostream os(location);
    command.getLoc().print(os);
    program.sources.push_back(
        {command.getNodeAttr().getInt(), std::move(location)});
  }
  if (!state.synced)
    return (*entry).emitOpError("allocated HPU entry must finish with PSYNC");
  for (const auto &binding : program.outputs)
    if (!memory[binding.buffer])
      return (*entry).emitOpError("missing DSTORE for export ") << binding.name;

  const auto &peaks = state.banks.peaks();
  program.resources.peakObjects = peaks.peakObjects;
  program.resources.peakRegularLines = peaks.peakRegularLines;
  program.resources.peakSmallLines = peaks.peakSmallLines;
  return program;
}

FailureOr<CompiledKernel> compile(ModuleOp source, const TargetConfig &target) {
  OwningOpRef<ModuleOp> polynomial;
  auto functions = source.getOps<func::FuncOp>();
  if (llvm::hasSingleElement(functions)) {
    auto entry = *functions.begin();
    if (entry.getNumResults() &&
        isa<fhe::CiphertextType>(entry.getResultTypes().front())) {
      auto expanded = fhe::lowerFheToPoly(source);
      if (failed(expanded))
        return failure();
      polynomial = std::move(*expanded);
    }
  }
  auto selected = selectInstructions(polynomial ? *polynomial : source, target);
  if (failed(selected))
    return failure();
  auto allocated = allocateObjects(**selected);
  if (failed(allocated))
    return failure();
  auto encoded = encodeCommands(**allocated);
  if (failed(encoded))
    return failure();
  return CompiledKernel{OwningOpRef<ModuleOp>(source.clone()),
                        std::move(polynomial), std::move(*selected),
                        std::move(*allocated), std::move(*encoded)};
}

} // namespace hpu::target
