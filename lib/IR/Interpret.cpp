#include "hpu/IR/Interpret.h"

#include "RingMath.h"
#include "hpu/Dialect/Poly/Poly.h"
#include "hpu/IR/Program.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <limits>
#include <numeric>

using namespace mlir;
using llvm::createStringError;
using llvm::Error;
using llvm::Expected;

namespace hpu::poly {
namespace {

using Values = llvm::DenseMap<Value, Words>;

Error errorAt(Operation *op, const Twine &message) {
  std::string error;
  llvm::raw_string_ostream out(error);
  op->getLoc().print(out);
  out << ": " << op->getName() << ": " << message;
  return createStringError(error);
}

RingOp ringOf(Operation *scope, RnsType type) {
  return SymbolTable::lookupNearestSymbolFrom<RingOp>(scope, type.getRingRef());
}

uint64_t add(uint64_t a, uint64_t b, uint64_t q) {
  uint64_t sum = a + b;
  return sum >= q ? sum - q : sum;
}

uint64_t sub(uint64_t a, uint64_t b, uint64_t q) {
  return a >= b ? a - b : q - (b - a);
}

void transform(MutableArrayRef<uint64_t> limb, uint64_t psi, uint64_t q,
               bool inverse) {
  size_t n = limb.size();
  uint64_t base = inverse ? inverseMod(psi, q) : psi;
  if (!inverse) {
    uint64_t twist = 1;
    for (auto &word : limb) {
      word = mulMod(word, twist, q);
      twist = mulMod(twist, psi, q);
    }
  }
  // Iterative mathematical DIT. The output index k refers to psi^(2k+1).
  for (size_t i = 1, j = 0; i < n; ++i) {
    size_t bit = n / 2;
    while (j & bit) {
      j ^= bit;
      bit /= 2;
    }
    j ^= bit;
    if (i < j)
      std::swap(limb[i], limb[j]);
  }
  for (size_t width = 2; width <= n; width *= 2) {
    uint64_t ratio = powMod(base, 2 * (n / width), q);
    for (size_t start = 0; start < n; start += width) {
      uint64_t twiddle = 1;
      for (size_t j = 0; j < width / 2; ++j) {
        size_t low = start + j, high = low + width / 2;
        uint64_t left = limb[low], right = mulMod(limb[high], twiddle, q);
        limb[low] = add(left, right, q);
        limb[high] = sub(left, right, q);
        twiddle = mulMod(twiddle, ratio, q);
      }
    }
  }
  if (inverse) {
    uint64_t scale = inverseMod(n % q, q);
    for (auto &word : limb) {
      word = mulMod(word, scale, q);
      scale = mulMod(scale, base, q);
    }
  }
}

class Crt {
public:
  explicit Crt(ArrayRef<int64_t> moduli) : moduli(moduli) {
    product = modulusProduct(moduli);
    // The unreduced sum can approach |basis| * product.
    product = product.zextOrTrunc(product.getActiveBits() +
                                  llvm::Log2_64_Ceil(moduli.size()));
    for (uint64_t modulus : moduli) {
      auto hat = product.udiv(modulus);
      inverses.push_back(inverseMod(hat.urem(modulus), modulus));
      weights.push_back(std::move(hat));
    }
  }

  llvm::APInt compose(ArrayRef<uint64_t> input, ArrayRef<size_t> positions,
                      size_t n, size_t index) const {
    llvm::APInt sum(product.getBitWidth(), 0);
    for (size_t i = 0; i < positions.size(); ++i) {
      uint64_t digit =
          mulMod(input[positions[i] * n + index], inverses[i], moduli[i]);
      sum += weights[i] * digit;
    }
    return sum;
  }

  llvm::APInt product;

private:
  ArrayRef<int64_t> moduli;
  SmallVector<uint64_t> inverses;
  SmallVector<llvm::APInt> weights;
};

size_t limbPosition(ArrayRef<int64_t> basis, int64_t limb) {
  return llvm::find(basis, limb) - basis.begin();
}

Words extend(ExtendBasisOp op, ArrayRef<uint64_t> input, RingOp ring,
             size_t n) {
  auto from = op.getInput().getType().getBasis();
  auto to = op.getResult().getType().getBasis();
  SmallVector<size_t> positions(from.size()), newPositions;
  std::iota(positions.begin(), positions.end(), 0);
  SmallVector<int64_t> moduli;
  for (int64_t limb : from)
    moduli.push_back(ring.getModuli()[limb]);
  Crt crt(moduli);

  Words result(n * to.size());
  for (auto [dst, limb] : llvm::enumerate(to)) {
    size_t src = limbPosition(from, limb);
    if (src == from.size())
      newPositions.push_back(dst);
    else
      llvm::copy(input.slice(src * n, n), result.begin() + dst * n);
  }
  bool canonical = op.getMode() == "canonical";
  for (size_t i = 0; i < n; ++i) {
    auto value = crt.compose(input, positions, n, i);
    if (canonical)
      value = value.urem(crt.product);
    for (size_t dst : newPositions)
      result[dst * n + i] = value.urem(ring.getModuli()[to[dst]]);
  }
  return result;
}

Words divide(RnsType fromType, RnsType toType, ArrayRef<uint64_t> input,
             RingOp ring, size_t n, std::optional<uint64_t> t) {
  auto from = fromType.getBasis();
  auto to = toType.getBasis();
  SmallVector<size_t> dropped, kept;
  SmallVector<int64_t> moduli;
  for (auto [pos, limb] : llvm::enumerate(from)) {
    if (llvm::is_contained(to, limb)) {
      kept.push_back(pos);
    } else {
      dropped.push_back(pos);
      moduli.push_back(ring.getModuli()[limb]);
    }
  }
  Crt crt(moduli);
  auto half = crt.product.lshr(1);
  SmallVector<uint64_t> divisor, inverses;
  for (int64_t limb : to) {
    uint64_t q = ring.getModuli()[limb];
    divisor.push_back(crt.product.urem(q));
    inverses.push_back(inverseMod(divisor.back(), q));
  }
  uint64_t tInverse = t ? inverseMod(crt.product.urem(*t), *t) : 0;

  Words result(n * to.size());
  for (size_t i = 0; i < n; ++i) {
    auto r = crt.compose(input, dropped, n, i).urem(crt.product);
    uint64_t u = t ? sub(0, mulMod(r.urem(*t), tInverse, *t), *t) : 0;
    bool aboveHalf = r.ugt(half);
    for (auto [dst, limb] : llvm::enumerate(to)) {
      uint64_t q = ring.getModuli()[limb];
      uint64_t correction = r.urem(q);
      if (t)
        correction = add(correction, mulMod(divisor[dst], u % q, q), q);
      else if (aboveHalf)
        correction = sub(correction, divisor[dst], q);
      result[dst * n + i] = mulMod(sub(input[kept[dst] * n + i], correction, q),
                                   inverses[dst], q);
    }
  }
  return result;
}

Expected<Words> compute(Operation &op, const Values &values) {
  auto type = cast<RnsType>(op.getResult(0).getType());
  auto ring = ringOf(&op, type);
  size_t n = ring.getDegree();
  auto basis = type.getBasis();
  if (basis.size() > Words().max_size() / n)
    return errorAt(&op, "result word count overflows");
  auto words = [&](Value value) -> const Words & {
    return values.find(value)->second;
  };
  if (auto assembly = dyn_cast<AssembleOp>(op)) {
    Words result;
    result.reserve(n * basis.size());
    for (Value limb : assembly.getLimbs())
      llvm::append_range(result, words(limb));
    return result;
  }
  Value value = op.getOperand(0);
  const auto &input = words(value);
  auto inputType = cast<RnsType>(value.getType());
  if (isa<SelectLimbsOp>(op)) {
    Words result;
    result.reserve(n * basis.size());
    for (int64_t limb : basis)
      llvm::append_range(result,
                         ArrayRef(input).slice(
                             limbPosition(inputType.getBasis(), limb) * n, n));
    return result;
  }
  if (auto extension = dyn_cast<ExtendBasisOp>(op))
    return extend(extension, input, ring, n);
  if (isa<DivideRoundOp, DivideModTOp>(op)) {
    auto withT = dyn_cast<DivideModTOp>(op);
    std::optional<uint64_t> t;
    if (withT)
      t = withT.getT();
    return divide(inputType, type, input, ring, n, t);
  }
  if (isa<NttOp, InttOp>(op)) {
    Words result = input;
    auto roots = *ring.getRoots();
    for (auto [index, limb] : llvm::enumerate(basis))
      transform(MutableArrayRef(result).slice(index * n, n), roots[limb],
                ring.getModuli()[limb], isa<InttOp>(op));
    return result;
  }
  if (auto automorphism = dyn_cast<AutomorphismOp>(op)) {
    uint64_t g = automorphism.getG();
    Words result(input.size());
    for (auto [index, limb] : llvm::enumerate(basis)) {
      uint64_t q = ring.getModuli()[limb];
      for (size_t i = 0; i < n; ++i) {
        if (type.getDomain() == "ntt") {
          uint64_t at = (g * (2 * i + 1)) & (2 * n - 1);
          result[index * n + i] = input[index * n + (at - 1) / 2];
        } else {
          uint64_t at = (g * i) & (2 * n - 1);
          uint64_t x = input[index * n + i];
          result[index * n + at % n] = at < n ? x : sub(0, x, q);
        }
      }
    }
    return result;
  }
  if (isa<AddOp, SubOp, MulPointwiseOp>(op)) {
    const auto &right = words(op.getOperand(1));
    auto arithmetic = isa<AddOp>(op) ? add : isa<SubOp>(op) ? sub : mulMod;
    Words result(input.size());
    for (auto [index, limb] : llvm::enumerate(basis)) {
      uint64_t q = ring.getModuli()[limb];
      for (size_t i = index * n; i < (index + 1) * n; ++i)
        result[i] = arithmetic(input[i], right[i], q);
    }
    return result;
  }
  return errorAt(&op, "polynomial interpreter has no implementation");
}

} // namespace

Expected<Evaluation> interpret(ModuleOp module, const Data &inputs) {
  if (failed(mlir::verify(module)) || failed(hpu::verifyProgram(module)))
    return createStringError("cannot interpret invalid HPU program");
  auto entry = *module.getOps<func::FuncOp>().begin();
  if (!isa<RnsType>(entry.getResultTypes().front()))
    return errorAt(entry, "polynomial interpreter requires hpupoly");
  if (inputs.size() != entry.getNumArguments())
    return errorAt(entry, "binding count differs from the polynomial entry");
  Values values;
  for (BlockArgument arg : entry.getArguments()) {
    auto name = entry
                    .getArgAttrOfType<StringAttr>(arg.getArgNumber(),
                                                  "hpupoly.bind_name")
                    .getValue();
    auto it = inputs.find(name);
    if (it == inputs.end())
      return errorAt(entry, Twine("missing polynomial input ") + name);
    auto type = cast<RnsType>(arg.getType());
    auto ring = ringOf(entry, type);
    size_t n = ring.getDegree();
    auto basis = type.getBasis();
    if (basis.size() > Words().max_size() / n ||
        it->second.size() != n * basis.size())
      return errorAt(entry, Twine("invalid input length for ") + name);
    for (auto [index, limb] : llvm::enumerate(basis)) {
      uint64_t q = ring.getModuli()[limb];
      if (llvm::any_of(ArrayRef(it->second).slice(index * n, n),
                       [q](uint64_t x) { return x >= q; }))
        return errorAt(entry, Twine("noncanonical input ") + name +
                                  " at limb " + Twine(limb));
    }
    values[arg] = it->second;
  }

  auto &block = entry.getBody().front();
  auto ret = cast<func::ReturnOp>(block.getTerminator());
  llvm::DenseSet<Value> live(ret.operand_begin(), ret.operand_end());
  for (Operation &op : llvm::reverse(block.without_terminator()))
    if (isa<CkksNodeOp>(op) ||
        (op.getNumResults() && live.contains(op.getResult(0))))
      live.insert(op.operand_begin(), op.operand_end());

  Evaluation result;
  llvm::DenseSet<int64_t> nodes;
  for (Operation &op : block.without_terminator()) {
    if (auto checkpoint = dyn_cast<CkksNodeOp>(op)) {
      int64_t node = checkpoint.getNodeAttr().getInt();
      if (!nodes.insert(node).second)
        return errorAt(&op, "duplicate CKKS snapshot node");
      auto type = cast<RnsType>(checkpoint.getComponents().front().getType());
      CkksSnapshot snapshot{node,
                            checkpoint.getSourceOp().str(),
                            checkpoint.getFamily().str(),
                            unsigned(type.getBasis().size()),
                            checkpoint.getScale().convertToDouble(),
                            {}};
      for (Value component : checkpoint.getComponents())
        snapshot.components.push_back(values.find(component)->second);
      result.ckksNodes.push_back(std::move(snapshot));
    } else if (op.getNumResults() && live.contains(op.getResult(0))) {
      auto evaluated = compute(op, values);
      if (!evaluated)
        return evaluated.takeError();
      values[op.getResult(0)] = std::move(*evaluated);
    }
  }
  for (auto [index, value] : llvm::enumerate(ret.getOperands())) {
    auto name =
        entry.getResultAttrOfType<StringAttr>(index, "hpupoly.export_name")
            .getValue();
    result.outputs[name] = values.find(value)->second;
  }
  return result;
}

} // namespace hpu::poly
