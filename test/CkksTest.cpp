#include "hpu/IR/Ckks.h"
#include "hpu/Dialect/Poly/Poly.h"
#include "hpu/IR/Program.h"
#include "hpu/Target/Kernel.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>

using namespace mlir;
using namespace hpu::target;
namespace poly = hpu::poly;

namespace {

void check(bool condition, StringRef message) {
  if (!condition) {
    llvm::errs() << message << '\n';
    std::exit(1);
  }
}

template <typename T> T require(llvm::Expected<T> result) {
  if (!result) {
    llvm::logAllUnhandledErrors(result.takeError(), llvm::errs());
    std::exit(1);
  }
  return std::move(*result);
}

KernelData makeInputs(const Executable &exe) {
  KernelData input;
  for (auto [index, binding] : llvm::enumerate(exe.inputs)) {
    auto &words = input[binding.name];
    words.resize(binding.degree);
    for (unsigned i = 0; i < words.size(); ++i)
      words[i] =
          (uint64_t(i + 12346) * (1349177 + 9 * i + index * binding.degree) +
           91 * index * i) %
          binding.modulus;
  }
  return input;
}

CompiledKernel compileFixture(ModuleOp module) {
  TargetConfig config;
  config.onlinePmul = true;
  config.ddrLines = 16384;
  auto kernel = compile(module, config);
  check(succeeded(kernel) && bool(kernel->polynomialIR),
        "expected a compiled CKKS program with its polynomial attachment");
  return std::move(*kernel);
}

void chain(ModuleOp source) {
  auto kernel = compileFixture(source);
  auto &exe = kernel.executable;
  auto entry = *kernel.polynomialIR->getOps<func::FuncOp>().begin();
  check(entry.getNumArguments() == 8 && entry.getNumResults() == 2,
        "expected four ciphertext and four digit-component RNS inputs");
  check(
      exe.inputs.size() == 44 && exe.outputs.size() == 6,
      "expected 16 ciphertext and 28 key limbs, and exactly six output limbs");
  check(exe.resources.stores - exe.resources.spillStores == 6,
        "node snapshots should not add output stores");
  auto extensions = entry.getOps<poly::ExtendBasisOp>();
  unsigned count = 0;
  for (auto extension : extensions) {
    check(extension.getMode() == "unreduced_crt",
          "Hybrid lift must use unreduced CRT");
    ++count;
  }
  check(count == 2, "top-level two-digit case must have two lifts");
  unsigned multiP = 0, rescale = 0;
  for (auto divide : entry.getOps<poly::DivideRoundOp>()) {
    auto from = divide.getInput().getType().getBasis();
    auto to = divide.getResult().getType().getBasis();
    multiP += from.size() == 7 && to.size() == 4;
    rescale += from.size() == 4 && to.size() == 3;
  }
  check(multiP == 2 && rescale == 2,
        "expected one multi-P rounding per component and one rescale");

  std::string text;
  llvm::raw_string_ostream out(text);
  kernel.polynomialIR.get()->print(out);
  auto reparsed = parseSourceString<ModuleOp>(text, source.getContext());
  check(bool(reparsed) && succeeded(hpu::verifyProgram(*reparsed)),
        "lowered CKKS text did not round trip");
  kernel.polynomialIR = std::move(reparsed);
  auto bound = require(hpu::target::bind(exe, makeInputs(exe)));
  auto checked = require(verify(kernel, bound));
  check(checked.ckksNodes.size() == 3,
        "expected the three CKKS node snapshots");
  std::array<unsigned, 3> levels{4, 4, 3};
  std::array<unsigned, 3> components{3, 2, 2};
  std::array<double, 3> scale{0x1p70, 0x1p70, 0x1p70 / 2147205121.0};
  for (auto [i, snapshot] : llvm::enumerate(checked.ckksNodes))
    check(snapshot.node == int64_t(i) && snapshot.level == levels[i] &&
              snapshot.components.size() == components[i] &&
              snapshot.scale == scale[i] && snapshot.family == "A",
          "unexpected CKKS snapshot signature");
  for (const auto &binding : exe.outputs) {
    auto found = checked.outputs.find(binding.name);
    check(found != checked.outputs.end(), "compiled export was not verified");
    check(binding.schemePort.getNumber("scale") == scale.back() &&
              binding.schemePort.getString("name") == "result",
          "output manifest should retain scale and logical name");
  }
}

void levels(ModuleOp source) {
  auto kernel = compileFixture(source);
  const auto &exe = kernel.executable;
  auto entry = *kernel.polynomialIR->getOps<func::FuncOp>().begin();
  unsigned digitOne = 0;
  for (auto arg : entry.getArguments()) {
    auto port = entry.getArgAttrOfType<DictionaryAttr>(arg.getArgNumber(),
                                                       "hpupoly.port");
    auto digit = port.getAs<IntegerAttr>("digit");
    if (!digit || digit.getInt() != 1)
      continue;
    ++digitOne;
    auto basis = cast<poly::RnsType>(arg.getType()).getBasis();
    check(basis == ArrayRef<int64_t>({0, 1, 2, 4, 5, 6}),
          "key at Q3 must preserve global P indices");
    for (Operation *use : arg.getUsers())
      check(use->getAttrOfType<IntegerAttr>("hpupoly.node").getInt() == 0,
            "the empty digit must be skipped at Q1");
  }
  check(digitOne == 2, "Q3 must still bind both original digit-1 components");
  unsigned cropped = 0, low = 0;
  for (auto extension : entry.getOps<poly::ExtendBasisOp>()) {
    auto basis = extension.getInput().getType().getBasis();
    if (basis == ArrayRef<int64_t>({2}))
      ++cropped;
    if (extension->getAttrOfType<IntegerAttr>("hpupoly.node").getInt() == 1)
      ++low;
  }
  check(cropped == 1 && low == 1,
        "expected a clipped Q3 digit and one Q1 digit");
  auto bound = require(hpu::target::bind(exe, makeInputs(exe)));
  auto checked = require(verify(kernel, bound));
  const auto &before = checked.ckksNodes[1];
  const auto &view = checked.ckksNodes[2];
  check(before.components == view.components && view.scale == 2.0 &&
            before.scale == 16.0,
        "set_scale must be a metadata-only view");
  check(exe.outputs[6].buffer == exe.outputs[8].buffer &&
            exe.outputs[7].buffer == exe.outputs[9].buffer,
        "equal coefficient exports should share the same DDR limbs");
}

void crtExamples(MLIRContext &context) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
!ab = !hpupoly.rns<@r, [0, 1], "coeff">
!abc = !hpupoly.rns<@r, [0, 1, 2], "coeff">
!c = !hpupoly.rns<@r, [2], "coeff">
module {
  "hpupoly.ring"() {sym_name = "r", degree = 1 : i64,
    moduli = array<i64: 3, 5, 7>} : () -> ()
  func.func @crt(%g: !ab {hpupoly.bind_name = "g"}, %x: !abc {hpupoly.bind_name = "x"})
      -> (!abc {hpupoly.export_name = "unreduced"}, !abc {hpupoly.export_name = "canonical"},
          !c {hpupoly.export_name = "rounded"}) {
    %u = "hpupoly.extend_basis"(%g) {mode = "unreduced_crt"} : (!ab) -> !abc
    %c = "hpupoly.extend_basis"(%g) {mode = "canonical"} : (!ab) -> !abc
    %d = "hpupoly.divide_round"(%x) : (!abc) -> !c
    return %u, %c, %d : !abc, !abc, !c
  }
}
)mlir",
                                            &context);
  check(bool(module), "could not parse CRT fixture");
  poly::Data inputs;
  inputs["g"] = {1, 2};
  for (uint64_t x : {7, 8}) {
    inputs["x"] = {x % 3, x % 5, x % 7};
    auto result = require(poly::interpret(*module, inputs));
    check(result.outputs["unreduced"] == poly::Words({1, 2, 1}) &&
              result.outputs["canonical"] == poly::Words({1, 2, 0}),
          "canonical and unreduced CRT must differ on the new limb");
    check(result.outputs["rounded"] == poly::Words({x - 7}),
          "D=15 must round once at the midpoint");
  }
}

} // namespace

int main(int argc, char **argv) {
  check(argc == 3, "expected the chain and level fixtures");
  DialectRegistry registry;
  hpu::registerDialects(registry);
  MLIRContext context(registry);
  auto first = parseSourceFile<ModuleOp>(argv[1], &context);
  auto second = parseSourceFile<ModuleOp>(argv[2], &context);
  check(bool(first) && bool(second), "could not parse CKKS fixtures");
  chain(*first);
  levels(*second);
  crtExamples(context);
}
