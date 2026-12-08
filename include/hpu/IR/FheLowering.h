#ifndef HPU_IR_FHE_LOWERING_H
#define HPU_IR_FHE_LOWERING_H

#include "mlir/IR/BuiltinOps.h"

namespace hpu::fhe {

/// Verify a scheme-level entry and expand its supported operations to hpupoly.
mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>>
lowerFheToPoly(mlir::ModuleOp source);

void registerFheLoweringPasses();

} // namespace hpu::fhe

#endif
