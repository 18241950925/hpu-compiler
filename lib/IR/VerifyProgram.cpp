#include "hpu/IR/Program.h"

#include "hpu/Dialect/Fhe/Fhe.h"
#include "hpu/Dialect/Poly/Poly.h"
#include "hpu/Dialect/Target/Target.h"
#include "hpu/IR/FheLowering.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/StringSet.h"

using namespace mlir;

namespace hpu {

void registerDialects(DialectRegistry &registry) {
  registry.insert<func::FuncDialect, fhe::HpuFheDialect, poly::HpuPolyDialect,
                  target::HpuTargetDialect>();
}

static LogicalResult verifyName(func::FuncOp entry, Attribute attr,
                                StringRef attrName, StringRef kind,
                                unsigned index, llvm::StringSet<> &names) {
  auto name = dyn_cast_if_present<StringAttr>(attr);
  if (!name || name.getValue().empty())
    return entry.emitOpError()
           << kind << " " << index << " requires a nonempty " << attrName;
  if (!names.insert(name.getValue()).second)
    return entry.emitOpError() << "duplicate " << kind << " name " << name;
  return success();
}

static LogicalResult verifySignature(func::FuncOp entry, StringRef stage) {
  auto verifyType = [&](Type type) -> LogicalResult {
    if (stage == "hpufhe")
      return fhe::verifyTypeInScope(entry, type);
    if (auto rns = dyn_cast<poly::RnsType>(type))
      return poly::verifyTypeInScope(entry, rns);
    return entry.emitOpError(
        "expected hpupoly RNS type in the polynomial stage");
  };

  std::string bindAttr = (Twine(stage) + ".bind_name").str();
  llvm::StringSet<> bindNames;
  for (auto [index, type] : llvm::enumerate(entry.getArgumentTypes()))
    if (failed(verifyType(type)) ||
        failed(verifyName(entry, entry.getArgAttr(index, bindAttr), bindAttr,
                          "argument", index, bindNames)))
      return failure();

  std::string exportAttr = (Twine(stage) + ".export_name").str();
  llvm::StringSet<> exportNames;
  for (auto [index, type] : llvm::enumerate(entry.getResultTypes())) {
    if (isa<fhe::EvaluationKeyType>(type))
      return entry.emitOpError("evaluation keys are read-only inputs");
    if (failed(verifyType(type)) ||
        failed(verifyName(entry, entry.getResultAttr(index, exportAttr),
                          exportAttr, "result", index, exportNames)))
      return failure();
  }
  return success();
}

LogicalResult verifyProgram(ModuleOp module) {
  func::FuncOp entry;
  for (Operation &op : module.getBody()->getOperations()) {
    if (auto function = dyn_cast<func::FuncOp>(op)) {
      if (entry)
        return function.emitOpError(
            "HPU program requires a single entry function");
      entry = function;
    } else if (!isa<fhe::ContextOp, poly::RingOp>(op)) {
      return op.emitOpError(
          "expected a context, ring or entry function at module scope");
    }
  }
  if (!entry)
    return module.emitOpError("HPU program requires a single entry function");
  if (!llvm::hasSingleElement(entry.getBody()) ||
      !isa<func::ReturnOp>(entry.getBody().front().getTerminator()))
    return entry.emitOpError(
        "HPU entry requires one basic block ending in func.return");
  if (entry.getNumResults() == 0)
    return entry.emitOpError("HPU entry requires at least one exported result");

  Type output = entry.getResultTypes().front();
  StringRef stage;
  if (isa<fhe::CiphertextType, fhe::PlaintextType, fhe::EvaluationKeyType>(
          output))
    stage = "hpufhe";
  else if (isa<poly::RnsType>(output))
    stage = "hpupoly";
  else
    return entry.emitOpError("expected an hpufhe or hpupoly entry result type");
  if (failed(verifySignature(entry, stage)))
    return failure();

  for (Operation &op : entry.getBody().front().without_terminator()) {
    if (!op.getName().isRegistered() ||
        op.getName().getDialectNamespace() != stage)
      return op.emitOpError("operation is outside the ")
             << stage << " entry stage";
    if (op.getNumRegions() || op.getNumSuccessors())
      return op.emitOpError("HPU entry requires straight-line operations");
  }
  return success();
}

namespace {

struct VerifyProgramPass
    : PassWrapper<VerifyProgramPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyProgramPass)

  StringRef getArgument() const final { return "hpu-verify-program"; }
  StringRef getDescription() const final {
    return "Verify a single-entry hpufhe or hpupoly program";
  }

  void runOnOperation() override {
    if (failed(verifyProgram(getOperation())))
      signalPassFailure();
  }
};

} // namespace

void registerPasses() {
  PassRegistration<VerifyProgramPass>();
  fhe::registerFheLoweringPasses();
}

} // namespace hpu
