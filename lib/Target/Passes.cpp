#include "Pipeline.h"

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/Support/MemoryBuffer.h"

using namespace mlir;

namespace hpu::target {
namespace {

void replaceModule(ModuleOp module, ModuleOp replacement) {
  module->setAttrs(replacement->getAttrDictionary());
  module->getRegion(0).takeBody(replacement->getRegion(0));
}

struct SelectPass : PassWrapper<SelectPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SelectPass)

  SelectPass() = default;
  SelectPass(const SelectPass &pass) : PassWrapper(pass) {}

  Option<std::string> targetFile{
      *this, "target-file",
      llvm::cl::desc(
          "Read target JSON (otherwise use the hpu.target module attribute)")};

  StringRef getArgument() const final { return "hpu-select"; }
  StringRef getDescription() const final {
    return "Select ABI 4 virtual HPU operations from a polynomial entry";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<HpuTargetDialect, func::FuncDialect>();
  }
  void runOnOperation() override {
    auto module = getOperation();
    auto target = getConfig(module);
    if (failed(target))
      return signalPassFailure();
    auto result = selectInstructions(module, *target);
    if (failed(result))
      return signalPassFailure();
    replaceModule(module, **result);
  }

private:
  FailureOr<TargetConfig> getConfig(ModuleOp module) {
    if (targetFile.empty())
      return readTarget(module);
    auto file = llvm::MemoryBuffer::getFile(targetFile.getValue());
    if (!file)
      return module.emitOpError("cannot read target JSON: ")
             << file.getError().message();
    auto target = parseTarget((*file)->getBuffer());
    if (!target)
      return module.emitOpError("invalid target JSON: ")
             << llvm::toString(target.takeError());
    return *target;
  }
};

struct AllocatePass : PassWrapper<AllocatePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AllocatePass)

  StringRef getArgument() const final { return "hpu-allocate"; }
  StringRef getDescription() const final {
    return "Plan HPU objects, banks and relocated DDR spans";
  }
  void runOnOperation() override {
    auto module = getOperation();
    auto result = allocateObjects(module);
    if (failed(result))
      return signalPassFailure();
    replaceModule(module, **result);
  }
};

struct ReplayPass : PassWrapper<ReplayPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ReplayPass)

  StringRef getArgument() const final { return "hpu-replay"; }
  StringRef getDescription() const final {
    return "Replay allocated HPU commands and check encoding and DMA spans";
  }
  void runOnOperation() override {
    if (failed(encodeCommands(getOperation())))
      signalPassFailure();
  }
};

} // namespace

void registerTargetPasses() {
  PassRegistration<SelectPass>();
  PassRegistration<AllocatePass>();
  PassRegistration<ReplayPass>();
}

} // namespace hpu::target
