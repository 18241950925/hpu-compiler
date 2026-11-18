#ifndef HPU_IR_CKKS_H
#define HPU_IR_CKKS_H

#include "mlir/IR/BuiltinOps.h"

namespace hpu::fhe {

/// Expand a verified CKKS entry into typed polynomial operations. The lowered
/// signature records the logical ports and the coefficient-sharing views.
mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>>
lowerCkksToPoly(mlir::ModuleOp source);

void registerCkksPasses();

} // namespace hpu::fhe

#endif
