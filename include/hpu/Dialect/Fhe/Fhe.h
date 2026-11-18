#ifndef HPU_DIALECT_FHE_FHE_H
#define HPU_DIALECT_FHE_FHE_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "hpu/Dialect/Fhe/FheOpsDialect.h.inc"

#define GET_TYPEDEF_CLASSES
#include "hpu/Dialect/Fhe/FheOpsTypes.h.inc"

#define GET_OP_CLASSES
#include "hpu/Dialect/Fhe/FheOps.h.inc"

namespace hpu::fhe {

/// Check a scheme-layer type against its context symbol at the given use.
mlir::LogicalResult verifyTypeInScope(mlir::Operation *use, mlir::Type type);

} // namespace hpu::fhe

#endif
