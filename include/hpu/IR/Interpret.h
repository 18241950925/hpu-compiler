#ifndef HPU_IR_INTERPRET_H
#define HPU_IR_INTERPRET_H

#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <string>
#include <vector>

namespace hpu::poly {

/// Each array is limb-major in the type's basis order. A limb uses natural
/// coefficient order or mathematical evaluation order, according to its type.
using Words = std::vector<uint64_t>;
using Data = llvm::StringMap<Words>;

struct CkksSnapshot {
  int64_t node;
  std::string sourceOp;
  std::string family;
  unsigned level;
  double scale;
  std::vector<Words> components;
};

struct Evaluation {
  Data outputs;
  std::vector<CkksSnapshot> ckksNodes;
};

llvm::Expected<Evaluation> interpret(mlir::ModuleOp module, const Data &inputs);

} // namespace hpu::poly

#endif
