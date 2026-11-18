#include "hpu/Dialect/Fhe/Fhe.h"
#include "hpu/IR/Program.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

int main() {
  DialectRegistry registry;
  hpu::registerDialects(registry);
  MLIRContext context(registry);
  context.loadAllAvailableDialects();
  OpBuilder builder(&context);
  Location loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  builder.setInsertionPointToStart(module->getBody());

  hpu::fhe::ContextOp::create(builder, loc, "ck", "ckks", 4, {17, 41}, {73},
                              {2, 3, 10}, {1, 1}, "hybrid-rns-v1", {}, {});
  auto ref = FlatSymbolRefAttr::get(&context, "ck");
  auto input = hpu::fhe::CiphertextType::get(&context, ref, "family", 2, 2,
                                             builder.getF64FloatAttr(8.0));
  auto key = hpu::fhe::EvaluationKeyType::get(&context, ref, "family", "relin",
                                              "hybrid-rns-v1", std::nullopt);
  auto signature = builder.getFunctionType({input, input, key}, {});
  auto entry = func::FuncOp::create(builder, loc, "chain", signature);
  Block *body = entry.addEntryBlock();
  entry.setArgAttr(0, "hpufhe.bind_name", builder.getStringAttr("x"));
  entry.setArgAttr(1, "hpufhe.bind_name", builder.getStringAttr("y"));
  entry.setArgAttr(2, "hpufhe.bind_name", builder.getStringAttr("rk"));
  builder.setInsertionPointToStart(body);
  auto product = hpu::fhe::MultiplyOp::create(
      builder, loc, body->getArgument(0), body->getArgument(1));
  auto relin = hpu::fhe::RelinearizeOp::create(
      builder, loc, product.getResult(), body->getArgument(2));
  auto rescale = hpu::fhe::RescaleOp::create(builder, loc, relin.getResult());
  auto resultType = rescale.getResult().getType();
  auto expected = hpu::fhe::CiphertextType::get(
      &context, ref, "family", 1, 2, builder.getF64FloatAttr(64.0 / 41.0));
  if (resultType != expected) {
    llvm::errs() << "unexpected inferred CKKS result type " << resultType
                 << '\n';
    return 1;
  }
  entry.setType(builder.getFunctionType(signature.getInputs(), {resultType}));
  entry.setResultAttr(0, "hpufhe.export_name", builder.getStringAttr("z"));
  func::ReturnOp::create(builder, loc, rescale.getResult());
  return failed(verify(*module)) || failed(hpu::verifyProgram(*module));
}
