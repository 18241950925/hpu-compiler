#ifndef HPU_DIALECT_TARGET_TARGET_H
#define HPU_DIALECT_TARGET_TARGET_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "hpu/Dialect/Target/TargetOpsDialect.h.inc"

#define GET_TYPEDEF_CLASSES
#include "hpu/Dialect/Target/TargetOpsTypes.h.inc"

#define GET_OP_CLASSES
#include "hpu/Dialect/Target/TargetOps.h.inc"

#endif
