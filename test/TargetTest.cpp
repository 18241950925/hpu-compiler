#include "hpu/Dialect/Fhe/Fhe.h"
#include "hpu/Dialect/Target/Target.h"
#include "../lib/Target/Banks.h"
#include "hpu/IR/Program.h"
#include "hpu/Target/Kernel.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>

using namespace hpu::target;
using llvm::StringRef;
using mlir::ModuleOp;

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

void checkError(llvm::Error error, StringRef expected) {
  check(bool(error), "expected a failure");
  auto message = llvm::toString(std::move(error));
  check(StringRef(message).contains(expected), message);
}

uint32_t powMod(uint32_t base, unsigned exponent, uint32_t q) {
  uint32_t result = 1;
  for (; exponent; exponent /= 2) {
    if (exponent % 2)
      result = uint64_t(result) * base % q;
    base = uint64_t(base) * base % q;
  }
  return result;
}

std::vector<uint32_t> directEvaluation(const std::vector<uint32_t> &coeff,
                                       uint32_t psi, uint32_t q) {
  std::vector<uint32_t> spectrum;
  for (unsigned k = 0; k < coeff.size(); ++k) {
    uint32_t at = powMod(psi, 2 * k + 1, q), value = 0;
    for (uint32_t term : llvm::reverse(coeff))
      value = (uint64_t(value) * at + term) % q;
    spectrum.push_back(value);
  }
  return spectrum;
}

std::vector<uint32_t> schoolbook(const std::vector<uint32_t> &x,
                                 const std::vector<uint32_t> &y, uint32_t q) {
  unsigned n = x.size();
  std::vector<uint32_t> z(n);
  for (unsigned i = 0; i < n; ++i)
    for (unsigned j = 0; j < n; ++j) {
      uint32_t p = uint64_t(x[i]) * y[j] % q;
      unsigned k = (i + j) % n;
      z[k] = (uint64_t(z[k]) + (i + j < n ? p : q - p)) % q;
    }
  return z;
}

std::vector<uint32_t> signal(unsigned n, uint32_t q, unsigned seed) {
  std::vector<uint32_t> x(n);
  for (unsigned i = 0; i < n; ++i)
    x[i] = (uint64_t(i + seed) * (i * i + 3751ull * seed + 1)) % q;
  return x;
}

CompiledKernel build(ModuleOp source, const TargetConfig &target) {
  auto result = compile(source, target);
  check(mlir::succeeded(result), "kernel compilation failed");
  return std::move(*result);
}

uint32_t residue(int64_t value, uint32_t modulus) {
  int64_t remainder = value % modulus;
  return remainder < 0 ? remainder + modulus : remainder;
}

void bgvModSwitch(ModuleOp source, const TargetConfig &target) {
  auto kernel = build(source, target);
  const auto &exe = kernel.executable;
  auto context = *source.getOps<hpu::fhe::ContextOp>().begin();
  auto q = context.getQ();
  uint32_t t = context.getTAttr().getInt();
  check(q.size() == 4 && t == 65537, "unexpected BGV fixture parameters");
  uint32_t initialFactor = powMod(q[3], t - 2, t);
  uint32_t firstInverse = powMod(q[2], t - 2, t);
  uint32_t secondInverse = powMod(q[1], t - 2, t);
  uint32_t midFactor = uint64_t(initialFactor) * firstInverse % t;
  uint32_t lastFactor = uint64_t(midFactor) * secondInverse % t;
  const int64_t residues[] = {0, 1, t - 1, t, q[2] - 1};
  auto drop = [&](int64_t value, uint32_t divisor, uint32_t inverse) {
    uint32_t r = residue(value, divisor);
    uint32_t u = residue(-int64_t(r % t) * inverse, t);
    return (value - r) / divisor - u;
  };
  auto spectrum = [&](const Binding &binding, StringRef name, int64_t level,
                      uint32_t factor) {
    const auto &port = binding.schemePort;
    auto component = port.getInteger("component");
    check(binding.ntt && binding.limb < unsigned(level) && component &&
              (*component == 0 || *component == 1) &&
              binding.modulus == q[binding.limb] &&
              port.getString("name") == name && port.getString("family") == "K" &&
              port.getInteger("level") == level &&
              port.getInteger("correction_factor") == factor,
          "incorrect BGV ciphertext binding");
    std::vector<uint32_t> coefficients(binding.degree);
    for (unsigned i = 0; i < coefficients.size(); ++i) {
      int64_t value = q[2] * (3 * i + 7 * *component) +
                      residues[(i + *component) % std::size(residues)];
      if (level < 3)
        value = drop(value, q[2], firstInverse);
      if (level < 2)
        value = drop(value, q[1], secondInverse);
      coefficients[i] = residue(value, binding.modulus);
    }
    return directEvaluation(coefficients, binding.root, binding.modulus);
  };
  check(exe.inputs.size() == 6 && exe.outputs.size() == 6 && initialFactor != 1,
        "wrong BGV signature or trivial test factor");
  KernelData inputs;
  for (const auto &binding : exe.inputs)
    inputs[binding.name] = spectrum(binding, "x", 3, initialFactor);
  auto bound = require(hpu::target::bind(exe, inputs));
  auto actual = require(verify(kernel, bound));
  size_t midCount = 0, lastCount = 0;
  for (const auto &binding : exe.outputs) {
    bool mid = binding.schemePort.getString("name") == "mid";
    auto expected = mid ? spectrum(binding, "mid", 2, midFactor)
                        : spectrum(binding, "result", 1, lastFactor);
    check(actual.outputs.find(binding.name)->second == expected,
          "BGV mod_switch differs from independent integer reference");
    if (mid)
      ++midCount;
    else
      ++lastCount;
  }
  check(midCount == 4 && lastCount == 2, "BGV export levels differ");
}

void divideModTBoundary(mlir::MLIRContext &context, const TargetConfig &target) {
  auto source = mlir::parseSourceString<ModuleOp>(R"mlir(
!input = !hpupoly.rns<@r, [0, 1], "coeff">
!output = !hpupoly.rns<@r, [0], "coeff">
module {
  "hpupoly.ring"() {sym_name = "r", degree = 128 : i64,
    moduli = array<i64: 65537, 131072>} : () -> ()
  func.func @divide(%x: !input {hpupoly.bind_name = "x"})
      -> (!output {hpupoly.export_name = "result"}) {
    %z = "hpupoly.divide_mod_t"(%x) {t = 4294967295 : i64} : (!input) -> !output
    return %z : !output
  }
}
)mlir", &context);
  check(bool(source), "could not parse modulus boundary fixture");
  auto kernel = build(*source, target);
  KernelData inputs;
  std::vector<uint32_t> expected;
  constexpr uint64_t q = 65537, d = 131072, t = UINT32_MAX;
  // The inverse of d = 2^17 is 2^15 modulo 2^32 - 1.
  for (uint64_t i = 0; i < 128; ++i) {
    uint64_t r = i * 997 % d;
    uint64_t u = (t - (r * (1 << 15)) % t) % t;
    inputs["x/q0"].push_back((d * i + r) % q);
    inputs["x/q1"].push_back(r);
    expected.push_back(residue(int64_t(i) - int64_t(u), q));
  }
  auto bound = require(hpu::target::bind(kernel.executable, inputs));
  auto actual = require(verify(kernel, bound));
  check(actual.outputs.find("result")->second == expected,
        "divide_mod_t differs at the maximum target modulus");
}

void independentForward(ModuleOp source, const TargetConfig &target) {
  auto kernel = build(source, target);
  const auto &exe = kernel.executable;
  check(exe.instructions.size() == 35 && exe.dma.size() == 17,
        "unexpected N=8192 instruction or DMA count");
  check(exe.resources.loadBytes + exe.resources.storeBytes == 72960 &&
            exe.resources.loads == 16 && exe.resources.stores == 1 &&
            exe.resources.peakRegularLines == 256 &&
            exe.resources.peakSmallLines == 6,
        "N=8192 baseline capacity or DMA totals differ from the design");
  check(exe.instructions[0] == 0x02b5402b &&
            exe.instructions[1] == 0x6000005b &&
            exe.instructions[2] == 0x04b500ab &&
            exe.instructions[3] == 0x0ab5202b &&
            exe.instructions[4] == 0x2041425b &&
            exe.instructions[6] == 0x4042005b &&
            exe.instructions.back() == 0x7000005b,
        "machine words differ from the v1.2 encoding");
  unsigned templates = 0;
  for (const auto &dma : exe.dma)
    if (exe.buffers[dma.buffer].kind == BufferKind::Template) {
      check(!dma.store && !dma.modOrRel && dma.cp && dma.mask == 32 &&
                dma.lines == 2 && dma.object == 2,
            "incorrect template DMA");
      ++templates;
    }
  check(templates == 14, "expected 14 template DMA loads");
  auto again = build(source, target);
  check(exe.instructions == again.executable.instructions &&
            staticImage(exe) == staticImage(again.executable),
        "recompilation changed words or data layout");

  const auto &binding = exe.inputs.front();
  KernelData inputs;
  auto &x = inputs["x"];
  x.resize(binding.degree);
  x[1] = 1;
  auto bound = require(hpu::target::bind(exe, inputs));
  auto offset = exe.buffers[binding.buffer].offset * 64;
  check(bound.initialImage[offset + binding.degree / 2] == 1 &&
            bound.initialImage[offset + 1] == 0,
        "coefficient BR input is incorrect");
  auto result = require(verify(kernel, bound));
  auto &spectrum = result.outputs.find("spectrum")->second;
  for (unsigned k = 0; k < spectrum.size(); ++k)
    check(spectrum[k] == powMod(binding.root, 2 * k + 1, binding.modulus),
          "NTT(X) differs from its independent odd-power evaluation");

  auto factor = llvm::find_if(exe.buffers, [](const Buffer &b) {
    return b.kind == BufferKind::Template;
  });
  // A valid but wrong lane template must fail the independent reference.
  bound.initialImage[factor->offset * 64] = 2;
  auto wrong = verify(kernel, bound);
  check(!wrong, "changing DMA twiddles should fail functional verification");
  checkError(wrong.takeError(), "export spectrum");
  kernel.executable.instructions[4] ^= 1u << 15;
  auto illegal = verify(kernel, bound);
  check(!illegal, "illegal instruction fields went undetected");
  checkError(illegal.takeError(), "instruction 4");

  TargetConfig unavailable = target;
  unavailable.onlinePmul = false;
  std::string diagnostic;
  mlir::ScopedDiagnosticHandler handler(source.getContext(),
                                        [&](mlir::Diagnostic &d) {
                                          diagnostic = d.str();
                                          return mlir::success();
                                        });
  check(mlir::failed(compile(source, unavailable)) &&
            StringRef(diagnostic).contains("online_pmul=true"),
        "missing target capability should prevent NTT lowering");
  unavailable.onlinePmul = true;
  unavailable.ddrLines = 128;
  check(mlir::failed(compile(source, unavailable)) &&
            StringRef(diagnostic).contains("DDR lines"),
        "too small a DDR window should fail before encoding");
}

void densePipeline(ModuleOp source, const TargetConfig &target) {
  constexpr unsigned n = 128;
  constexpr uint32_t q = 65537, psi = 282;
  auto kernel = build(source, target);
  KernelData inputs;
  inputs["x"] = signal(n, q, 3);
  inputs["y"] = signal(n, q, 9);
  auto independent = signal(n, q, 5);
  inputs["s"] = directEvaluation(independent, psi, q);
  auto bound = require(hpu::target::bind(kernel.executable, inputs));
  auto verified = require(verify(kernel, bound));
  auto get = [&](StringRef name) -> const auto & {
    return verified.outputs.find(name)->second;
  };
  check(get("product") == schoolbook(inputs["x"], inputs["y"], q),
        "negacyclic product differs from schoolbook");
  check(get("roundtrip") == inputs["x"], "forward/inverse round trip differs");
  check(get("inverse") == independent,
        "independently prepared inverse input differs");
  check(get("spectrum") == directEvaluation(inputs["x"], psi, q),
        "direct DFT differs");
  check(get("same_spectrum") == get("spectrum") &&
            kernel.executable.outputs[3].buffer ==
                kernel.executable.outputs[4].buffer,
        "duplicate logical exports should share a physical buffer");
  inputs["x"].pop_back();
  auto shortInput = hpu::target::bind(kernel.executable, inputs);
  check(!shortInput, "invalid input length accepted");
  checkError(shortInput.takeError(), "127 words");
}

void spillKernel(mlir::MLIRContext &context, const TargetConfig &target) {
  std::string ir;
  llvm::raw_string_ostream os(ir);
  os << R"mlir(
!c = !hpupoly.rns<@r, [0], "coeff">
!t = !hpupoly.rns<@r, [0], "ntt">
module {
  "hpupoly.ring"() {sym_name = "r", degree = 65536 : i64,
    moduli = array<i64: 2013265921>, roots = array<i64: 1286330022>} : () -> ()
  func.func @pressure()mlir";
  for (unsigned i = 0; i < 5; ++i)
    os << (i ? ", " : "") << "%x" << i << ": !c {hpupoly.bind_name = \"in" << i
       << "\"}";
  os << ") -> (!t {hpupoly.export_name = \"spectrum\"}";
  for (unsigned i = 0; i < 4; ++i)
    os << ", !c {hpupoly.export_name = \"out" << i << "\"}";
  os << ") {\n";
  for (unsigned i = 0; i < 5; ++i)
    os << "  %v" << i << " = \"hpupoly.add\"(%x" << i << ", %x" << i
       << ") : (!c, !c) -> !c\n";
  os << R"mlir(
    %s = "hpupoly.ntt"(%v4) : (!c) -> !t
    return %s, %v0, %v1, %v2, %v3 : !t, !c, !c, !c, !c
  }
}
)mlir";
  auto module = mlir::parseSourceString<ModuleOp>(ir, &context);
  check(bool(module), "could not parse resource pressure fixture");
  auto kernel = build(*module, target);
  check(kernel.executable.resources.spillStores >= 1 &&
            kernel.executable.resources.reloads >= 1 &&
            kernel.executable.resources.peakRegularLines == 5120,
        "N=65536 case must spill a dirty live value to make room for NTT");
  KernelData inputs;
  for (unsigned i = 0; i < 5; ++i)
    inputs["in" + std::to_string(i)] = signal(65536, 2013265921, 5 + i);
  auto bound = require(hpu::target::bind(kernel.executable, inputs));
  require(verify(kernel, bound));
}

void bankFailures() {
  auto load = [](Banks &banks, unsigned slot, unsigned lines, unsigned mask) {
    Instruction command{Opcode::Load, slot};
    command.mask = mask;
    return banks.apply(command, lines);
  };
  auto ok = [&](llvm::Error error) {
    if (error)
      check(false, llvm::toString(std::move(error)));
  };
  {
    Banks banks(4);
    for (unsigned i = 0; i < 5; ++i)
      ok(load(banks, i, 1024, 1u << i));
    ok(load(banks, 5, 2, 32));
    checkError(banks.apply({Opcode::Ntt, 0, 0, 5}), "input bank 0");
    check(banks.lookup(0)->bank == 0,
          "failed stage changed the original object");
  }
  {
    Banks banks(4);
    for (unsigned i = 0; i < 8; ++i)
      ok(load(banks, i, 128, 1));
    ok(banks.apply({Opcode::Free, 1}));
    ok(banks.apply({Opcode::Free, 3}));
    checkError(load(banks, 8, 129, 1), "256 reserved");
  }
  {
    Banks banks(5);
    for (unsigned i = 0; i < 13; ++i)
      ok(load(banks, i, 2, 32));
    check(banks.lookup(0)->base == 6, "odd R requires even template alignment");
    checkError(load(banks, 13, 2, 32), "no allowed bank interval");
    ok(load(banks, 0, 2, 32));
    check(banks.lookup(0)->base == 6,
          "replacement should reclaim its own interval");
  }
}

void replayFailures(ModuleOp source, const TargetConfig &target) {
  auto kernel = build(source, target);
  auto module = *kernel.allocatedIR;
  auto entry = *module.getOps<mlir::func::FuncOp>().begin();
  mlir::Builder builder(source.getContext());
  std::string diagnostic;
  mlir::ScopedDiagnosticHandler handler(source.getContext(),
                                        [&](mlir::Diagnostic &d) {
                                          diagnostic = d.str();
                                          return mlir::success();
                                        });
  auto reject = [&](StringRef message) {
    diagnostic.clear();
    check(mlir::failed(encodeCommands(module)) &&
              StringRef(diagnostic).contains(message),
          diagnostic.empty() ? "invalid allocated program accepted"
                             : diagnostic);
  };
  auto commands = entry.getOps<CommandOp>();
  auto store = *llvm::find_if(
      commands, [](CommandOp op) { return op.getOpcode() == "dstore"; });
  auto release = mlir::cast<CommandOp>(store->getNextNode());
  auto savedArgs = release.getArgsAttr();
  release.setArgsAttr(builder.getDenseI64ArrayAttr({store.getArgs().front()}));
  reject("is not resident");
  release.setArgsAttr(savedArgs);

  auto stage = *llvm::find_if(
      commands, [](CommandOp op) { return op.getOpcode() == "pntt"; });
  auto stageArgs = stage.getArgs();
  stage.setArgsAttr(
      builder.getDenseI64ArrayAttr({stageArgs[0], stageArgs[1], 1}));
  reject("expected a matching factor template");
  stage.setArgsAttr(builder.getDenseI64ArrayAttr(stageArgs));

  auto table = *module.getOps<BufferOp>().begin();
  auto dataAttr = table.getDataAttr();
  llvm::SmallVector<int32_t> data(dataAttr.asArrayRef());
  constexpr uint32_t q = 65537;
  constexpr uint64_t mu = UINT64_MAX / q;
  data[4] = q;
  data[5] = uint32_t(mu);
  data[6] = mu >> 32;
  table.setDataAttr(builder.getDenseI32ArrayAttr(data));
  auto select = *llvm::find_if(
      commands, [](CommandOp op) { return op.getOpcode() == "pmodld"; });
  auto savedSelect = select.getArgsAttr();
  select.setArgsAttr(builder.getDenseI64ArrayAttr({1}));
  reject("active modulus 65537 differs from limb modulus");
  select.setArgsAttr(savedSelect);
  table.setDataAttr(dataAttr);

  // Active q/mu live in registers after PMODLD. An intermediate wait
  // preserves that context and the live object table.
  auto freeTable = *llvm::find_if(commands, [](CommandOp op) {
    return op.getOpcode() == "pfree" && op.getArgs().front() == 0;
  });
  freeTable->moveAfter(select);
  mlir::OpBuilder insert(freeTable);
  insert.setInsertionPointAfter(freeTable);
  CommandOp::create(insert, select.getLoc(), builder.getStringAttr("psync"),
                    builder.getDenseI64ArrayAttr({}),
                    builder.getI64IntegerAttr(-1), {}, {});
  diagnostic.clear();
  auto encoded = encodeCommands(module);
  check(mlir::succeeded(encoded), diagnostic);
  kernel.executable = std::move(*encoded);
  KernelData inputs;
  inputs["x"] = signal(8192, 2146713601, 3);
  auto bound = require(hpu::target::bind(kernel.executable, inputs));
  require(verify(kernel, bound));
}

} // namespace

int main(int argc, char **argv) {
  check(argc == 3, "expected NTT fixtures or --bgv <source.mlir>");
  mlir::DialectRegistry registry;
  hpu::registerDialects(registry);
  mlir::MLIRContext context(registry);
  TargetConfig target;
  target.onlinePmul = true;
  target.ddrLines = 16384;
  if (StringRef(argv[1]) == "--bgv") {
    auto source = mlir::parseSourceFile<ModuleOp>(argv[2], &context);
    check(bool(source), "could not parse BGV fixture");
    bgvModSwitch(*source, target);
    divideModTBoundary(context, target);
    return 0;
  }
  auto ntt = mlir::parseSourceFile<ModuleOp>(argv[1], &context);
  auto dense = mlir::parseSourceFile<ModuleOp>(argv[2], &context);
  check(bool(ntt) && bool(dense), "could not parse NTT fixtures");
  independentForward(*ntt, target);
  densePipeline(*dense, target);
  spillKernel(context, target);
  bankFailures();
  replayFailures(*ntt, target);
}
