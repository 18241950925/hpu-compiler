#include "hpu/IR/Program.h"
#include "hpu/Target/Kernel.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  hpu::registerDialects(registry);
  hpu::registerPasses();
  hpu::target::registerTargetPasses();
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "HPU compiler IR driver\n", registry));
}
