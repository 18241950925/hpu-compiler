#include "hpu/Dialect/Target/Target.h"

#include "../../IR/RingMath.h"
#include "../../Target/Pipeline.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

#include <limits>

using namespace mlir;

#include "hpu/Dialect/Target/TargetOpsDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "hpu/Dialect/Target/TargetOpsTypes.cpp.inc"

#define GET_OP_CLASSES
#include "hpu/Dialect/Target/TargetOps.cpp.inc"

namespace hpu::target {

void HpuTargetDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "hpu/Dialect/Target/TargetOpsTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "hpu/Dialect/Target/TargetOps.cpp.inc"
      >();
}

static LogicalResult checkRing(llvm::function_ref<InFlightDiagnostic()> error,
                               int64_t degree, int64_t modulus, int64_t root,
                               bool needsRoot) {
  if (degree < 128 || degree > 65536 || !isRingDegree(degree))
    return error() << "HPU degree must be a power of two in [128, 65536]";
  if (modulus < 65537 || modulus > std::numeric_limits<uint32_t>::max())
    return error() << "HPU modulus must be in [65537, 2^32 - 1]";
  if ((root != 0 || needsRoot) &&
      (!isOddPrime(modulus) || !isNegacyclicRoot(root, degree, modulus)))
    return error()
           << "HPU NTT requires a primitive 2N-th root over a prime modulus";
  return success();
}

LogicalResult PolyType::verify(llvm::function_ref<InFlightDiagnostic()> error,
                               int64_t degree, int64_t modulus, int64_t root,
                               StringRef layout, int64_t completed) {
  if (failed(checkRing(error, degree, modulus, root, layout != "coeff_br")))
    return failure();
  unsigned stages = llvm::Log2_32(degree);
  if (layout == "coeff_br" || layout == "ntt_physical") {
    if (completed == 0)
      return success();
  } else if (layout == "forward") {
    if (completed >= 0 && completed < stages)
      return success();
  } else if (layout == "inverse") {
    if (completed >= 1 && completed <= stages)
      return success();
  }
  return error()
         << "invalid HPU polynomial layout or number of completed stages";
}

LogicalResult
TemplateType::verify(llvm::function_ref<InFlightDiagnostic()> error,
                     int64_t degree, int64_t modulus, int64_t root,
                     StringRef kind, int64_t stage) {
  if (failed(checkRing(error, degree, modulus, root, kind != "scale")))
    return failure();
  if (kind == "pre" || kind == "post" || kind == "scale") {
    if (stage == -1)
      return success();
  } else if (kind == "forward" || kind == "inverse") {
    if (stage >= 0 && stage < llvm::Log2_32(degree))
      return success();
  }
  return error() << "invalid HPU factor role or stage";
}

bool isBoundary(PolyType type) {
  return type.getLayout() == "coeff_br" || type.getLayout() == "ntt_physical";
}

bool isCoefficientReduction(PolyType input, PolyType output) {
  return input.getLayout() == "coeff_br" && output.getLayout() == "coeff_br" &&
         input.getDegree() == output.getDegree();
}

llvm::Expected<PolyType> transformResult(PolyType input, TemplateType factors,
                                         Opcode opcode) {
  auto ring = asRing(input);
  auto table = asRing(factors);
  if (ring.degree != table.degree || ring.modulus != table.modulus ||
      ring.root != table.root)
    return llvm::createStringError(
        "data and factor template must have the same N, q and root");

  auto result = [&](StringRef layout, unsigned completed = 0) {
    return PolyType::get(input.getContext(), ring.degree, ring.modulus,
                         ring.root, layout, completed);
  };
  auto layout = input.getLayout();
  auto kind = factors.getKind();
  auto stage = factors.getStage();
  unsigned stages = llvm::Log2_32(ring.degree);
  if (opcode == Opcode::MulOnline && kind == "scale" && isBoundary(input))
    return input;
  if (opcode == Opcode::MulOnline && kind == "pre" && layout == "coeff_br")
    return result("forward");
  if (opcode == Opcode::MulOnline && kind == "post" && layout == "inverse" &&
      input.getCompleted() == stages)
    return result("coeff_br");
  if (opcode == Opcode::Ntt && kind == "forward" && layout == "forward" &&
      input.getCompleted() == stage)
    return stage + 1 == stages ? result("ntt_physical")
                               : result("forward", stage + 1);
  if (opcode == Opcode::Intt && kind == "inverse" &&
      ((layout == "ntt_physical" && stage == 0) ||
       (layout == "inverse" && input.getCompleted() == stage)))
    return result("inverse", stage + 1);
  return llvm::createStringError(
      "factor role and stage do not match the data layout/progress");
}

LogicalResult InputOp::verify() {
  if (getName().empty() || getRing().empty() || getLimbAttr().getInt() < 0 ||
      !isBoundary(getResult().getType()))
    return emitOpError(
        "requires a named input with ring, limb and external layout");
  return success();
}

LogicalResult FactorsOp::verify() {
  auto type = getResult().getType();
  auto scalar = getScalarAttr();
  if ((type.getKind() == "scale") != bool(scalar) ||
      (scalar && (scalar.getInt() < 1 || scalar.getInt() >= type.getModulus())))
    return emitOpError(
        "requires a nonzero canonical scalar for scale templates");
  return success();
}

LogicalResult SplatOp::verify() {
  auto type = getResult().getType();
  if (!isBoundary(type) || getResidueAttr().getInt() < 0 ||
      getResidueAttr().getInt() >= type.getModulus())
    return emitOpError(
        "requires a canonical residue and complete polynomial layout");
  return success();
}

LogicalResult ReduceOp::verify() {
  if (getNodeAttr().getInt() < 0 ||
      !isCoefficientReduction(getInput().getType(), getResult().getType()))
    return emitOpError(
        "requires BR coefficient types with matching degree and a source node");
  return success();
}

LogicalResult ExportOp::verify() {
  if (getName().empty() || getRing().empty() || getLimbAttr().getInt() < 0 ||
      getNodeAttr().getInt() < -1 || !isBoundary(getInput().getType()))
    return emitOpError("requires a named export of a complete polynomial");
  return success();
}

static LogicalResult verifyTransform(Operation *op, PolyType input,
                                     TemplateType factors, PolyType result,
                                     int64_t node, Opcode opcode) {
  if (node < 0)
    return op->emitOpError("requires a nonnegative source node");
  auto expected = transformResult(input, factors, opcode);
  if (!expected)
    return op->emitOpError() << llvm::toString(expected.takeError());
  if (*expected != result)
    return op->emitOpError() << "expected transform result type " << *expected;
  return success();
}

LogicalResult MulOnlineOp::verify() {
  return verifyTransform(*this, getInput().getType(), getParameters().getType(),
                         getResult().getType(), getNodeAttr().getInt(),
                         Opcode::MulOnline);
}

LogicalResult NttStageOp::verify() {
  return verifyTransform(*this, getInput().getType(), getParameters().getType(),
                         getResult().getType(), getNodeAttr().getInt(),
                         Opcode::Ntt);
}

LogicalResult InttStageOp::verify() {
  return verifyTransform(*this, getInput().getType(), getParameters().getType(),
                         getResult().getType(), getNodeAttr().getInt(),
                         Opcode::Intt);
}

LogicalResult PointwiseOp::verify() {
  if (!pointwiseOpcode(getKind()) || getNodeAttr().getInt() < 0 ||
      !isBoundary(getResult().getType()))
    return emitOpError(
        "requires add, sub or mul on complete polynomials and a source node");
  return success();
}

LogicalResult BufferOp::verify() {
  auto kind = parseBufferKind(getKind());
  int64_t offset = getOffsetAttr().getInt(), lines = getLinesAttr().getInt();
  if (!kind || offset < 0 || lines < 1 || lines > 1024 ||
      offset > std::numeric_limits<uint32_t>::max())
    return emitOpError("requires a known buffer kind and encodable DDR span");
  auto data = getDataAttr();
  auto type = getParameterTypeAttr();
  if (*kind == BufferKind::Template) {
    if (lines != templateLines || !type || !isa<TemplateType>(type.getValue()))
      return emitOpError(
          "template buffer requires two lines and a factor type");
  } else if (type) {
    return emitOpError("parameter_type is only valid on template buffers");
  }
  auto valueType = getValueTypeAttr();
  if (*kind == BufferKind::Constant) {
    auto poly =
        valueType ? dyn_cast<PolyType>(valueType.getValue()) : PolyType();
    if (!poly || !isBoundary(poly) || poly.getDegree() != lines * wordsPerLine)
      return emitOpError("constant buffer requires a complete polynomial type "
                         "with matching length");
  } else if (valueType) {
    return emitOpError("value_type is only valid on constant buffers");
  }
  bool constant = *kind == BufferKind::Template ||
                  *kind == BufferKind::ModulusTable ||
                  *kind == BufferKind::Constant;
  if (constant && (!data || data.size() != lines * wordsPerLine))
    return emitOpError("constant payload word count must match the DDR span");
  if (!constant && data)
    return emitOpError("input/output/scratch buffers carry no static payload");
  return success();
}

LogicalResult BindingOp::verify() {
  auto type = dyn_cast<PolyType>(getValueType());
  if ((getKind() != "input" && getKind() != "output") || getName().empty() ||
      getRing().empty() || getLimbAttr().getInt() < 0 ||
      getLimb() > std::numeric_limits<unsigned>::max() || !type ||
      !isBoundary(type))
    return emitOpError(
        "requires an input or output binding of a complete polynomial");
  return success();
}

LogicalResult CommandOp::verify() {
  auto instruction = parseInstruction(getOpcode(), getArgs());
  if (!instruction)
    return emitOpError() << llvm::toString(instruction.takeError());
  if (instruction->isDma() != bool(getBufferAttr()) ||
      getNodeAttr().getInt() < -1)
    return emitOpError("DMA commands require a resolved buffer reference and "
                       "valid source node");
  if (auto type = getResidueTypeAttr())
    if (instruction->opcode != Opcode::Copy || !isa<PolyType>(type.getValue()))
      return emitOpError(
          "residue_type is only valid for a PMUL immediate reduction");
  return success();
}

namespace {
struct Objects : SideEffects::Resource::Base<Objects> {
  StringRef getName() final { return "HPU objects"; }
};
struct Ddr : SideEffects::Resource::Base<Ddr> {
  StringRef getName() final { return "HPU DDR"; }
};
struct Modulus : SideEffects::Resource::Base<Modulus> {
  StringRef getName() final { return "HPU modulus context"; }
};
struct Completion : SideEffects::Resource::Base<Completion> {
  StringRef getName() final { return "HPU completion"; }
};
} // namespace

void CommandOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  auto read = [&](SideEffects::Resource *r) {
    effects.emplace_back(MemoryEffects::Read::get(), r);
  };
  auto write = [&](SideEffects::Resource *r) {
    effects.emplace_back(MemoryEffects::Write::get(), r);
  };
  // Every instruction participates in command ordering.
  write(Completion::get());
  auto opcode = parseOpcode(getOpcode());
  if (!opcode)
    return;
  read(Objects::get());
  switch (*opcode) {
  case Opcode::Load:
    read(Ddr::get());
    write(Objects::get());
    break;
  case Opcode::Store:
    write(Ddr::get());
    if (getArgs().size() >= 2 && getArgs()[1] == 1)
      write(Objects::get());
    break;
  case Opcode::ModLd:
    write(Modulus::get());
    break;
  case Opcode::Free:
    write(Objects::get());
    break;
  case Opcode::Sync:
    read(Ddr::get());
    read(Modulus::get());
    break;
  default:
    read(Modulus::get());
    write(Objects::get());
    break;
  }
}

} // namespace hpu::target
