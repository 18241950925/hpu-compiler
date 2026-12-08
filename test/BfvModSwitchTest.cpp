#include "hpu/Dialect/Fhe/Fhe.h"
#include "hpu/IR/Program.h"
#include "hpu/Target/Kernel.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#ifdef HPU_TEST_MODIFIED_SEAL
#include "IntegerSealOracle.h"
#include <exception>
#endif

#include <array>
#include <cstdlib>

using namespace hpu::target;

namespace {

void check(bool condition, llvm::StringRef message) {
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

std::string limbName(llvm::StringRef port, size_t component, size_t limb) {
  return (port + "/c" + llvm::Twine(component) + "/q" + llvm::Twine(limb))
      .str();
}

size_t checkReadback(const CompiledKernel &kernel, const KernelData &inputs,
                     const KernelData &expected) {
  const auto &exe = kernel.executable;
  auto bound = require(hpu::target::bind(exe, inputs));
  auto actual = require(verify(kernel, bound));
  check(actual.outputs.size() == expected.size(), "wrong BFV export count");
  size_t compared = 0;
  for (const auto &binding : exe.outputs) {
    auto reference = expected.find(binding.name);
    check(!binding.ntt && reference != expected.end() &&
              reference->second.size() == binding.degree,
          "unexpected BFV coefficient export");
    const auto &buffer = exe.buffers[binding.buffer];
    const auto &output = actual.outputs.find(binding.name)->second;
    unsigned shift = 32 - llvm::Log2_32(binding.degree);
    for (uint32_t i = 0; i < binding.degree; ++i) {
      size_t physical = llvm::reverseBits(i) >> shift;
      uint32_t word = reference->second[i];
      if (output[i] != word ||
          actual.readbackImage[size_t(buffer.offset) * 64 + physical] != word) {
        llvm::errs() << "BFV export " << binding.name << " coefficient " << i
                     << " differs from the reference in natural or BR order\n";
        std::exit(1);
      }
      ++compared;
    }
  }
  return compared;
}

void checkRounding(const CompiledKernel &kernel, hpu::fhe::ContextOp context) {
  size_t degree = context.getDegree();
  auto moduli = context.getQ();
  uint64_t firstDivisor = moduli[2], secondDivisor = moduli[1];
  const std::array<uint64_t, 4> residues{
      0, firstDivisor / 2, firstDivisor / 2 + 1, firstDivisor - 1};

  KernelData inputs, expected;
  for (size_t component = 0; component < 2; ++component) {
    std::array<std::vector<uint32_t>, 3> top;
    std::array<std::vector<uint32_t>, 2> mid;
    std::vector<uint32_t> last;
    for (size_t i = 0; i < degree; ++i) {
      // Exercise both sides of the rounding boundary at each level.
      uint64_t middle = secondDivisor * ((i + component) % 3) +
                        secondDivisor / 2 - (i / 4) % 2;
      uint64_t coefficient =
          firstDivisor * middle + residues[(i + component) % residues.size()];
      uint64_t rounded = (coefficient + firstDivisor / 2) / firstDivisor;
      for (size_t limb = 0; limb < top.size(); ++limb)
        top[limb].push_back(coefficient % moduli[limb]);
      for (size_t limb = 0; limb < mid.size(); ++limb)
        mid[limb].push_back(rounded % moduli[limb]);
      last.push_back(((rounded + secondDivisor / 2) / secondDivisor) %
                     moduli[0]);
    }
    for (size_t limb = 0; limb < top.size(); ++limb)
      inputs[limbName("x", component, limb)] = std::move(top[limb]);
    for (size_t limb = 0; limb < mid.size(); ++limb)
      expected[limbName("mid", component, limb)] = std::move(mid[limb]);
    expected[limbName("result", component, 0)] = std::move(last);
  }
  llvm::outs() << "BFV rounding boundaries: "
               << checkReadback(kernel, inputs, expected) << " coefficients\n";
}

} // namespace

int main(int argc, char **argv) {
  check(
      argc == 2 ||
          ((argc == 3 || argc == 4) && llvm::StringRef(argv[2]) == "--seal"),
      "usage: hpu-bfv-mod-switch-test <source.mlir> [--seal [reference-dir]]");
  mlir::DialectRegistry registry;
  hpu::registerDialects(registry);
  mlir::MLIRContext context(registry);
  auto source = mlir::parseSourceFile<mlir::ModuleOp>(argv[1], &context);
  check(bool(source), "could not parse BFV mod_switch fixture");
  auto scheme = *source->getOps<hpu::fhe::ContextOp>().begin();
  TargetConfig target;
  target.onlinePmul = true;
  target.ddrLines = 4096;
  auto kernel = compile(*source, target);
  check(mlir::succeeded(kernel), "BFV compilation failed");
  if (argc == 2) {
    checkRounding(*kernel, scheme);
    return 0;
  }
#ifdef HPU_TEST_MODIFIED_SEAL
  try {
    hpu::test::checkIntegerModSwitch(*kernel, argc == 4 ? argv[3] : nullptr);
  } catch (const std::exception &error) {
    llvm::errs() << error.what() << '\n';
    return 1;
  }
#else
  check(false, "modified-SEAL support is disabled");
#endif
  return 0;
}
