#ifndef HPU_IR_PROGRAM_H
#define HPU_IR_PROGRAM_H

#include "mlir/IR/BuiltinOps.h"

namespace hpu {

void registerDialects(mlir::DialectRegistry &registry);

/// Check the entry point, stage, symbol references and binding/export names.
/// The module must already have passed MLIR's operation verifiers.
mlir::LogicalResult verifyProgram(mlir::ModuleOp module);

void registerPasses();

} // namespace hpu

#endif
