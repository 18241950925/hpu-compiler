#ifndef HPU_TARGET_PIPELINE_H
#define HPU_TARGET_PIPELINE_H

#include "hpu/Dialect/Target/Target.h"
#include "hpu/Target/Kernel.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

#include "Instruction.h"
#include "Ntt.h"

namespace hpu::target {

llvm::Error checkTarget(const TargetConfig &target);
mlir::FailureOr<TargetConfig> readTarget(mlir::ModuleOp module);
mlir::FailureOr<mlir::func::FuncOp> getEntry(mlir::ModuleOp module);
mlir::LogicalResult checkStage(mlir::ModuleOp module, bool allocated);

std::optional<BufferKind> parseBufferKind(llvm::StringRef name);
std::optional<Opcode> pointwiseOpcode(llvm::StringRef kind);
bool isBoundary(PolyType type);
bool isCoefficientReduction(PolyType input, PolyType output);

llvm::Expected<PolyType> transformResult(PolyType input, TemplateType factors,
                                         Opcode opcode);

Ring asRing(PolyType type);
Ring asRing(TemplateType type);
llvm::Expected<uint32_t> readModulus(llvm::ArrayRef<uint32_t> table,
                                     unsigned id);

/// Interpret inputs that have passed the kernel's binding checks.
llvm::Expected<poly::Evaluation> evaluate(const CompiledKernel &kernel,
                                          const KernelData &inputs);
llvm::Expected<std::vector<uint32_t>>
replay(const Executable &executable, llvm::ArrayRef<uint32_t> image);

} // namespace hpu::target

#endif
