#include "Pipeline.h"

#include "llvm/ADT/StringSwitch.h"

#include <limits>

using namespace llvm;
using namespace mlir;

namespace hpu::target {

Error checkTarget(const TargetConfig &target) {
  if (target.isa != "hpu-objects64-v1.2" || target.nttDataAbi != 4 ||
      target.twiddleChains != twiddleChains)
    return createStringError(
        "target requires hpu-objects64-v1.2, NTT ABI 4 and K=8");
  if (target.modTableLines < 1 || target.modTableLines > 16)
    return createStringError("mod_table_lines must be in [1, 16]");
  if (target.ddrLines == 0)
    return createStringError("ddr_lines must be positive");
  return Error::success();
}

Expected<TargetConfig> parseTarget(StringRef jsonText) {
  auto jsonValue = json::parse(jsonText);
  if (!jsonValue)
    return jsonValue.takeError();
  const auto *object = jsonValue->getAsObject();
  if (!object)
    return createStringError("expected a JSON target object");
  auto isa = object->getString("isa");
  auto online = object->getBoolean("online_pmul");
  auto readCount = [&](StringRef key) -> std::optional<uint32_t> {
    auto value = object->getInteger(key);
    if (!value || *value < 0 || *value > std::numeric_limits<uint32_t>::max())
      return std::nullopt;
    return static_cast<uint32_t>(*value);
  };
  auto abi = readCount("ntt_data_abi");
  auto chains = readCount("twiddle_chains");
  auto table = readCount("mod_table_lines");
  auto window = readCount("ddr_lines");
  if (!isa || !online || !abi || !chains || !table || !window)
    return createStringError("expected isa, online_pmul, ntt_data_abi, "
                             "twiddle_chains, mod_table_lines and ddr_lines");
  TargetConfig target{isa->str(), *online, *abi, *chains, *table, *window};
  if (Error error = checkTarget(target))
    return error;
  return target;
}

json::Object targetJson(const TargetConfig &target) {
  return json::Object{{"isa", target.isa},
                      {"online_pmul", target.onlinePmul},
                      {"ntt_data_abi", target.nttDataAbi},
                      {"twiddle_chains", target.twiddleChains},
                      {"mod_table_lines", target.modTableLines},
                      {"ddr_lines", target.ddrLines}};
}

DictionaryAttr targetAttr(MLIRContext *ctx, const TargetConfig &target) {
  Builder builder(ctx);
  return builder.getDictionaryAttr({
      builder.getNamedAttr("isa", builder.getStringAttr(target.isa)),
      builder.getNamedAttr("online_pmul",
                           builder.getBoolAttr(target.onlinePmul)),
      builder.getNamedAttr("ntt_data_abi",
                           builder.getI64IntegerAttr(target.nttDataAbi)),
      builder.getNamedAttr("twiddle_chains",
                           builder.getI64IntegerAttr(target.twiddleChains)),
      builder.getNamedAttr("mod_table_lines",
                           builder.getI64IntegerAttr(target.modTableLines)),
      builder.getNamedAttr("ddr_lines",
                           builder.getI64IntegerAttr(target.ddrLines)),
  });
}

FailureOr<TargetConfig> readTarget(ModuleOp module) {
  auto attr = module->getAttrOfType<DictionaryAttr>("hpu.target");
  if (!attr)
    return module.emitOpError("requires an hpu.target dictionary");
  auto isa = attr.getAs<StringAttr>("isa");
  auto online = attr.getAs<BoolAttr>("online_pmul");
  auto readCount = [&](StringRef key) -> std::optional<uint32_t> {
    auto field = attr.getAs<IntegerAttr>(key);
    if (!field || !field.getType().isSignlessInteger(64) ||
        field.getInt() < 0 ||
        field.getInt() > std::numeric_limits<uint32_t>::max())
      return std::nullopt;
    return static_cast<uint32_t>(field.getInt());
  };
  auto abi = readCount("ntt_data_abi");
  auto chains = readCount("twiddle_chains");
  auto table = readCount("mod_table_lines");
  auto window = readCount("ddr_lines");
  if (!isa || !online || !abi || !chains || !table || !window)
    return module.emitOpError(
        "hpu.target requires isa, online_pmul, ntt_data_abi, "
        "twiddle_chains, mod_table_lines and ddr_lines");
  TargetConfig target{
      isa.getValue().str(), online.getValue(), *abi, *chains, *table, *window};
  if (Error error = checkTarget(target))
    return module.emitOpError() << toString(std::move(error));
  return target;
}

StringRef bufferKindName(BufferKind kind) {
  switch (kind) {
  case BufferKind::Input:
    return "input";
  case BufferKind::Output:
    return "output";
  case BufferKind::Scratch:
    return "scratch";
  case BufferKind::ModulusTable:
    return "modulus_table";
  case BufferKind::Template:
    return "template";
  case BufferKind::Constant:
    return "constant";
  }
  llvm_unreachable("unknown HPU buffer kind");
}

std::optional<BufferKind> parseBufferKind(StringRef name) {
  return llvm::StringSwitch<std::optional<BufferKind>>(name)
      .Case("input", BufferKind::Input)
      .Case("output", BufferKind::Output)
      .Case("scratch", BufferKind::Scratch)
      .Case("modulus_table", BufferKind::ModulusTable)
      .Case("template", BufferKind::Template)
      .Case("constant", BufferKind::Constant)
      .Default(std::nullopt);
}

std::optional<Opcode> pointwiseOpcode(StringRef kind) {
  return llvm::StringSwitch<std::optional<Opcode>>(kind)
      .Case("add", Opcode::Add)
      .Case("sub", Opcode::Sub)
      .Case("mul", Opcode::Mul)
      .Default(std::nullopt);
}

Ring asRing(PolyType type) {
  return {uint32_t(type.getDegree()), uint32_t(type.getModulus()),
          uint32_t(type.getRoot())};
}

Ring asRing(TemplateType type) {
  return {uint32_t(type.getDegree()), uint32_t(type.getModulus()),
          uint32_t(type.getRoot())};
}

} // namespace hpu::target
