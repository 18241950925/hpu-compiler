#include "IntegerSealOracle.h"

#include "hpu/IR/Program.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

#include <stdexcept>

int main(int argc, char **argv) {
  if (argc != 2 && argc != 3) {
    llvm::errs() << "usage: hpu-bgv-seal-test <source.mlir> [reference-dir]\n";
    return 1;
  }
  try {
    mlir::DialectRegistry registry;
    hpu::registerDialects(registry);
    mlir::MLIRContext context(registry);
    auto module = mlir::parseSourceFile<mlir::ModuleOp>(argv[1], &context);
    if (!module)
      return 1;
    hpu::target::TargetConfig target;
    target.onlinePmul = true;
    target.ddrLines = 16384;
    auto kernel = hpu::target::compile(*module, target);
    if (mlir::failed(kernel))
      return 1;
    hpu::test::checkIntegerModSwitch(*kernel, argc == 3 ? argv[2] : nullptr);
  } catch (const std::exception &error) {
    llvm::errs() << error.what() << '\n';
    return 1;
  }
  return 0;
}
