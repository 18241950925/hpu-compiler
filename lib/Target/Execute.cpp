#include "Pipeline.h"

#include "Banks.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using llvm::ArrayRef;
using llvm::createStringError;
using llvm::Error;
using llvm::Expected;

namespace hpu::target {

std::vector<uint32_t> staticImage(const Executable &executable) {
  std::vector<uint32_t> memory(size_t(executable.imageLines) * wordsPerLine, 0);
  for (const auto &buffer : executable.buffers)
    llvm::copy(buffer.data,
               memory.begin() + size_t(buffer.offset) * wordsPerLine);
  return memory;
}

static Error checkInputs(const Executable &executable,
                         const KernelData &inputs) {
  for (const auto &binding : executable.inputs) {
    auto actual = inputs.find(binding.name);
    if (actual == inputs.end())
      return createStringError("missing input %s", binding.name.c_str());
    if (actual->second.size() != binding.degree)
      return createStringError("input %s has %zu words, expected %u",
                               binding.name.c_str(), actual->second.size(),
                               binding.degree);
    for (auto [index, word] : llvm::enumerate(actual->second))
      if (word >= binding.modulus)
        return createStringError("input %s word %zu is not canonical modulo %u",
                                 binding.name.c_str(), index, binding.modulus);
  }
  for (const auto &input : inputs)
    if (llvm::none_of(executable.inputs, [&](const Binding &binding) {
          return binding.name == input.getKey();
        }))
      return createStringError("unknown input %s",
                               input.getKey().str().c_str());
  return Error::success();
}

Expected<BoundKernel> bind(const Executable &executable,
                           const KernelData &inputs) {
  if (auto error = checkInputs(executable, inputs))
    return error;
  BoundKernel bound{inputs, staticImage(executable)};
  for (const auto &binding : executable.inputs) {
    const auto &natural = inputs.find(binding.name)->second;
    auto words =
        binding.ntt ? packSpectrum(natural) : permuteCoefficients(natural);
    const auto &buffer = executable.buffers[binding.buffer];
    llvm::copy(words, bound.initialImage.begin() +
                          size_t(buffer.offset) * wordsPerLine);
  }
  return bound;
}

namespace {
class Machine {
public:
  Machine(const Executable &program, ArrayRef<uint32_t> input)
      : program(program), banks(program.target.modTableLines),
        memory(input.begin(), input.end()) {}

  Expected<std::vector<uint32_t>> run();

private:
  Error step(Instruction inst, unsigned index);
  Error dma(Instruction inst, unsigned index);
  Error calculate(Instruction inst);

  const Executable &program;
  Banks banks;
  std::vector<uint32_t> memory;
  std::array<std::vector<uint32_t>, objectCount> data;
  std::optional<unsigned> tableSlot;
  uint32_t modulus = 0;
  unsigned nextDma = 0;
  bool synced = false;
};

Error Machine::dma(Instruction inst, unsigned index) {
  if (nextDma >= program.dma.size())
    return createStringError("missing DMA sideband record");
  const auto &record = program.dma[nextDma++];
  bool store = inst.opcode == Opcode::Store;
  if (record.instruction != index || record.buffer >= program.buffers.size() ||
      record.object != inst.dst || record.store != store ||
      record.mask != inst.mask || record.modOrRel != inst.modOrRel ||
      record.cp != inst.cp)
    return createStringError("encoded DMA fields differ from the sideband");
  const auto &buffer = program.buffers[record.buffer];
  size_t offset = size_t(record.offset) * wordsPerLine;
  size_t count = size_t(record.lines) * wordsPerLine;
  if (record.offset != buffer.offset || record.lines != buffer.lines ||
      offset > memory.size() || count > memory.size() - offset)
    return createStringError(
        "DMA span exceeds or differs from its DDR allocation");
  if (store && buffer.kind != BufferKind::Output &&
      buffer.kind != BufferKind::Scratch)
    return createStringError("DSTORE would modify a read-only buffer");
  if (auto error = banks.apply(inst, record.lines))
    return error;
  auto &object = data[inst.dst];
  auto start = memory.begin() + offset;
  if (!store) {
    if (tableSlot == inst.dst)
      tableSlot.reset();
    if (inst.modOrRel)
      tableSlot = inst.dst;
    object.assign(start, start + count);
  } else {
    llvm::copy(object, start);
    if (inst.modOrRel)
      object.clear();
  }
  return Error::success();
}

Error Machine::calculate(Instruction inst) {
  if (!modulus)
    return createStringError("no active modulus");
  if (inst.opcode == Opcode::MulOnline && !program.target.onlinePmul)
    return createStringError("target does not support online PMUL");
  if (auto error = banks.apply(inst))
    return error;
  bool stage = inst.opcode == Opcode::Ntt || inst.opcode == Opcode::Intt;
  const auto &lhs = data[stage ? inst.dst : inst.lhs];
  const auto &rhs = data[inst.rhs];
  auto noncanonical = [&](uint32_t word) { return word >= modulus; };
  if (inst.opcode != Opcode::Copy && llvm::any_of(lhs, noncanonical))
    return createStringError("noncanonical residue in the first data operand");

  std::vector<uint32_t> result;
  if (stage) {
    if (inst.index >= llvm::Log2_32(lhs.size()))
      return createStringError("transform stage exceeds log2(N)");
    auto full = expandFactors(rhs, modulus, lhs.size() / (2 * wordsPerLine));
    if (!full)
      return full.takeError();
    result =
        runStage(lhs, *full, modulus, inst.index, inst.opcode == Opcode::Intt);
  } else if (inst.opcode == Opcode::Copy) {
    result = lhs;
    for (uint32_t &word : result)
      word %= modulus;
  } else {
    auto apply = [&](ArrayRef<uint32_t> right, auto operation) {
      result.resize(lhs.size());
      for (unsigned i = 0; i < lhs.size(); ++i)
        result[i] = operation(lhs[i], right[i], modulus);
    };
    if (inst.opcode == Opcode::MulOnline) {
      auto factors = expandFactors(rhs, modulus, lhs.size() / wordsPerLine);
      if (!factors)
        return factors.takeError();
      apply(*factors, mulResidues);
    } else {
      if (llvm::any_of(rhs, noncanonical))
        return createStringError(
            "noncanonical residue in the second data operand");
      auto operation = inst.opcode == Opcode::Add   ? addResidues
                       : inst.opcode == Opcode::Sub ? subResidues
                                                    : mulResidues;
      apply(rhs, operation);
    }
  }
  data[inst.dst] = std::move(result);
  return Error::success();
}

Error Machine::step(Instruction inst, unsigned index) {
  synced = inst.opcode == Opcode::Sync;
  if (inst.isDma())
    return dma(inst, index);
  switch (inst.opcode) {
  case Opcode::ModLd: {
    if (!tableSlot)
      return createStringError("PMODLD requires a resident modulus table");
    auto q = readModulus(data[*tableSlot], inst.index);
    if (!q)
      return q.takeError();
    modulus = *q;
    return Error::success();
  }
  case Opcode::Sync:
    return Error::success();
  case Opcode::Free:
    if (auto error = banks.apply(inst))
      return error;
    data[inst.dst].clear();
    if (tableSlot == inst.dst)
      tableSlot.reset();
    return Error::success();
  default:
    return calculate(inst);
  }
}

Expected<std::vector<uint32_t>> Machine::run() {
  if (memory.size() != size_t(program.imageLines) * wordsPerLine)
    return createStringError(
        "initial image length differs from the compiled allocation plan");
  for (auto [index, word] : llvm::enumerate(program.instructions)) {
    auto fault = [&](Error error) -> Error {
      std::string why = llvm::toString(std::move(error));
      if (index >= program.sources.size())
        return createStringError("instruction %zu: %s", index, why.c_str());
      const auto &origin = program.sources[index];
      return createStringError("instruction %zu, node %lld %s: %s", index,
                               static_cast<long long>(origin.node),
                               origin.location.c_str(), why.c_str());
    };
    auto inst = decode(word);
    if (!inst)
      return fault(inst.takeError());
    if (auto error = step(*inst, index))
      return fault(std::move(error));
  }
  if (!synced || nextDma != program.dma.size())
    return createStringError("instruction stream must finish with PSYNC and "
                             "consume all DMA records");
  return std::move(memory);
}

poly::Data regroupInputs(const Executable &exe, const KernelData &inputs) {
  poly::Data polynomials;
  for (const auto &binding : exe.inputs) {
    const auto &words = inputs.find(binding.name)->second;
    auto &polynomial = polynomials[binding.polynomial];
    polynomial.insert(polynomial.end(), words.begin(), words.end());
  }
  return polynomials;
}

} // namespace

Expected<poly::Evaluation> evaluate(const CompiledKernel &kernel,
                                    const KernelData &inputs) {
  return poly::interpret(
      kernel.polynomialIR ? kernel.polynomialIR.get() : kernel.source.get(),
      regroupInputs(kernel.executable, inputs));
}

Expected<std::vector<uint32_t>> replay(const Executable &executable,
                                       ArrayRef<uint32_t> image) {
  return Machine(executable, image).run();
}

Expected<Verification> verify(const CompiledKernel &kernel,
                              const BoundKernel &bound) {
  if (auto error = checkInputs(kernel.executable, bound.inputs))
    return error;
  auto output = replay(kernel.executable, bound.initialImage);
  if (!output)
    return output.takeError();
  auto reference = evaluate(kernel, bound.inputs);
  if (!reference)
    return reference.takeError();

  Verification verified{
      {}, std::move(*output), std::move(reference->ckksNodes)};
  for (const auto &binding : kernel.executable.outputs) {
    auto entry = reference->outputs.find(binding.polynomial);
    size_t start = size_t(binding.position) * binding.degree;
    if (entry == reference->outputs.end() ||
        start + binding.degree > entry->second.size())
      return createStringError(
          "export %s length differs from the mathematical reference",
          binding.name.c_str());
    auto expected = ArrayRef(entry->second).slice(start, binding.degree);
    const auto &buffer = kernel.executable.buffers[binding.buffer];
    auto physical =
        ArrayRef(verified.readbackImage)
            .slice(size_t(buffer.offset) * wordsPerLine, binding.degree);
    auto natural =
        binding.ntt ? unpackSpectrum(physical) : permuteCoefficients(physical);
    auto mismatch =
        std::mismatch(natural.begin(), natural.end(), expected.begin());
    if (mismatch.first != natural.end())
      return createStringError(
          "export %s limb %u natural index %zu: expected %llu, read %u",
          binding.name.c_str(), binding.limb,
          size_t(mismatch.first - natural.begin()),
          static_cast<unsigned long long>(*mismatch.second), *mismatch.first);
    verified.outputs[binding.name] = std::move(natural);
  }
  return verified;
}

} // namespace hpu::target
