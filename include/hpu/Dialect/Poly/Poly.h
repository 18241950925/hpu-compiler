#ifndef HPU_DIALECT_POLY_POLY_H
#define HPU_DIALECT_POLY_POLY_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "hpu/Dialect/Poly/PolyOpsDialect.h.inc"

#define GET_TYPEDEF_CLASSES
#include "hpu/Dialect/Poly/PolyOpsTypes.h.inc"

#define GET_OP_CLASSES
#include "hpu/Dialect/Poly/PolyOps.h.inc"

namespace hpu::poly {

/// Check an RNS type against its ring symbol at the given use.
mlir::LogicalResult verifyTypeInScope(mlir::Operation *use, RnsType type);

} // namespace hpu::poly

#endif
