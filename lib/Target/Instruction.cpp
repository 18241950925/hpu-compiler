#include "Instruction.h"

#include "llvm/ADT/STLExtras.h"

using namespace llvm;

namespace hpu::target {

namespace {

constexpr llvm::StringRef names[] = {"padd",  "psub",  "pmul",  "pmul_online",
                                     "copy",  "pntt",  "pintt", "pmodld",
                                     "psync", "pfree", "dload", "dstore"};

ArrayRef<unsigned> limits(Opcode opcode) {
  static constexpr unsigned binary[] = {63, 63, 63};
  static constexpr unsigned copy[] = {63, 63};
  static constexpr unsigned stage[] = {63, 63, 15};
  static constexpr unsigned mod[] = {255};
  static constexpr unsigned free[] = {63};
  static constexpr unsigned load[] = {63, 63, 1, 1};
  static constexpr unsigned store[] = {63, 1, 1};
  switch (opcode) {
  case Opcode::Add:
  case Opcode::Sub:
  case Opcode::Mul:
  case Opcode::MulOnline:
    return binary;
  case Opcode::Copy:
    return copy;
  case Opcode::Ntt:
  case Opcode::Intt:
    return stage;
  case Opcode::ModLd:
    return mod;
  case Opcode::Sync:
    return {};
  case Opcode::Free:
    return free;
  case Opcode::Load:
    return load;
  case Opcode::Store:
    return store;
  }
  llvm_unreachable("unknown HPU opcode");
}

} // namespace

StringRef opcodeName(Opcode opcode) {
  return names[static_cast<unsigned>(opcode)];
}

std::optional<Opcode> parseOpcode(StringRef name) {
  for (auto [index, opcode] : llvm::enumerate(names))
    if (opcode == name)
      return static_cast<Opcode>(index);
  return std::nullopt;
}

Expected<Instruction> parseInstruction(StringRef name, ArrayRef<int64_t> args) {
  auto opcode = parseOpcode(name);
  if (!opcode)
    return createStringError("unsupported assigned opcode %s",
                             name.str().c_str());
  ArrayRef<unsigned> fields = limits(*opcode);
  if (fields.size() != args.size())
    return createStringError("expected %zu operands for %s", fields.size(),
                             name.str().c_str());
  for (auto [index, values] : llvm::enumerate(llvm::zip_equal(args, fields))) {
    auto [argument, limit] = values;
    if (argument < 0 || uint64_t(argument) > limit)
      return createStringError("operand %zu of %s must be in [0, %u]", index,
                               name.str().c_str(), limit);
  }

  Instruction inst{*opcode};
  if (*opcode == Opcode::Sync)
    return inst;
  if (*opcode == Opcode::ModLd) {
    inst.index = args[0];
    return inst;
  }
  inst.dst = args[0];
  switch (*opcode) {
  case Opcode::Add:
  case Opcode::Sub:
  case Opcode::Mul:
  case Opcode::MulOnline:
    inst.lhs = args[1];
    inst.rhs = args[2];
    if (*opcode == Opcode::MulOnline &&
        (inst.rhs == inst.dst || inst.rhs == inst.lhs))
      return createStringError(
          "online PMUL requires a distinct parameter object");
    break;
  case Opcode::Copy:
    inst.lhs = args[1];
    break;
  case Opcode::Ntt:
  case Opcode::Intt:
    inst.rhs = args[1];
    inst.index = args[2];
    if (inst.rhs == inst.dst)
      return createStringError(
          "transform requires a distinct parameter object");
    break;
  case Opcode::Load:
    inst.mask = args[1];
    inst.modOrRel = args[2];
    inst.cp = args[3];
    if (inst.modOrRel && inst.mask != 0 && inst.mask != 0x20)
      return createStringError("modulus-table mask must be 0 or 0x20");
    break;
  case Opcode::Store:
    inst.modOrRel = args[1];
    inst.cp = args[2];
    break;
  default:
    break;
  }
  return inst;
}

SmallVector<int64_t> instructionArgs(Instruction inst) {
  switch (inst.opcode) {
  case Opcode::Add:
  case Opcode::Sub:
  case Opcode::Mul:
  case Opcode::MulOnline:
    return {inst.dst, inst.lhs, inst.rhs};
  case Opcode::Copy:
    return {inst.dst, inst.lhs};
  case Opcode::Ntt:
  case Opcode::Intt:
    return {inst.dst, inst.rhs, inst.index};
  case Opcode::ModLd:
    return {inst.index};
  case Opcode::Free:
    return {inst.dst};
  case Opcode::Sync:
    return {};
  case Opcode::Load:
    return {inst.dst, inst.mask, inst.modOrRel, inst.cp};
  case Opcode::Store:
    return {inst.dst, inst.modOrRel, inst.cp};
  }
  llvm_unreachable("unknown HPU opcode");
}

uint32_t encode(Instruction inst) {
  constexpr uint32_t custom0 = 0x5b, custom1 = 0x2b;
  constexpr uint32_t dmaRegisters = (10u << 15) | (11u << 20);
  uint32_t dst = inst.dst << 22;
  uint32_t lhs = inst.lhs << 16;
  uint32_t rhs = inst.rhs << 8;
  switch (inst.opcode) {
  case Opcode::Add:
    return dst | lhs | rhs | custom0;
  case Opcode::Sub:
    return (1u << 28) | dst | lhs | rhs | custom0;
  case Opcode::Mul:
    return (2u << 28) | dst | lhs | rhs | custom0;
  case Opcode::MulOnline:
    return (2u << 28) | dst | lhs | (1u << 14) | rhs | custom0;
  case Opcode::Copy:
    return (2u << 28) | dst | lhs | (1u << 8) | (1u << 7) | custom0;
  case Opcode::Ntt:
  case Opcode::Intt: {
    unsigned opc = inst.opcode == Opcode::Ntt ? 4 : 5;
    return (opc << 28) | dst | (inst.rhs << 16) | (inst.index << 12) | custom0;
  }
  case Opcode::ModLd:
    return (6u << 28) | (inst.index << 8) | custom0;
  case Opcode::Sync:
    return (7u << 28) | custom0;
  case Opcode::Free:
    return (8u << 28) | (inst.dst << 16) | custom0;
  case Opcode::Load:
  case Opcode::Store: {
    unsigned dir = inst.opcode == Opcode::Store;
    return (inst.dst << 26) | dmaRegisters | ((inst.mask >> 5) << 25) |
           (unsigned(inst.modOrRel) << 14) | (unsigned(inst.cp) << 13) |
           (dir << 12) | ((inst.mask & 31) << 7) | custom1;
  }
  }
  llvm_unreachable("unknown HPU opcode");
}

Expected<Instruction> decode(uint32_t word) {
  unsigned dst = (word >> 22) & 63, lhs = (word >> 16) & 63;
  unsigned rhs = (word >> 8) & 63;
  std::optional<Instruction> inst;
  if ((word & 127) == 0x2b) {
    bool store = word & (1u << 12);
    inst = Instruction{store ? Opcode::Store : Opcode::Load, word >> 26};
    inst->mask = ((word >> 7) & 31) | (((word >> 25) & 1) << 5);
    inst->modOrRel = word & (1u << 14);
    inst->cp = word & (1u << 13);
  } else if ((word & 127) == 0x5b) {
    switch (word >> 28) {
    case 0:
      inst = Instruction{Opcode::Add, dst, lhs, rhs};
      break;
    case 1:
      inst = Instruction{Opcode::Sub, dst, lhs, rhs};
      break;
    case 2:
      if (word & (1u << 7))
        inst = Instruction{Opcode::Copy, dst, lhs};
      else
        inst = Instruction{word & (1u << 14) ? Opcode::MulOnline : Opcode::Mul,
                           dst, lhs, rhs};
      break;
    case 4:
    case 5:
      inst = Instruction{word >> 28 == 4 ? Opcode::Ntt : Opcode::Intt, dst, 0,
                         lhs, (word >> 12) & 15};
      break;
    case 6:
      inst = Instruction{Opcode::ModLd, 0, 0, 0, (word >> 8) & 255};
      break;
    case 7:
      inst = Instruction{Opcode::Sync};
      break;
    case 8:
      inst = Instruction{Opcode::Free, lhs};
      break;
    }
  }
  if (!inst || encode(*inst) != word ||
      (inst->opcode == Opcode::Store && inst->mask != 0))
    return createStringError("illegal or reserved HPU instruction word 0x%08x",
                             word);
  return parseInstruction(opcodeName(inst->opcode), instructionArgs(*inst));
}

} // namespace hpu::target
