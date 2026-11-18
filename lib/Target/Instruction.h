#ifndef HPU_TARGET_INSTRUCTION_H
#define HPU_TARGET_INSTRUCTION_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <optional>

namespace hpu::target {

enum class Opcode {
  Add,
  Sub,
  Mul,
  MulOnline,
  Copy,
  Ntt,
  Intt,
  ModLd,
  Sync,
  Free,
  Load,
  Store
};

struct Instruction {
  Opcode opcode;
  unsigned dst = 0;
  unsigned lhs = 0;
  unsigned rhs = 0;
  unsigned index = 0;
  unsigned mask = 0;
  bool modOrRel = false;
  bool cp = false;

  bool isDma() const {
    return opcode == Opcode::Load || opcode == Opcode::Store;
  }
};

llvm::StringRef opcodeName(Opcode opcode);
std::optional<Opcode> parseOpcode(llvm::StringRef name);
llvm::Expected<Instruction> parseInstruction(llvm::StringRef name,
                                             llvm::ArrayRef<int64_t> args);
llvm::SmallVector<int64_t> instructionArgs(Instruction instruction);
uint32_t encode(Instruction instruction);
llvm::Expected<Instruction> decode(uint32_t word);

} // namespace hpu::target

#endif
