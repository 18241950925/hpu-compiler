#include "hpu/Target/Delivery.h"

#include "Pipeline.h"
#include "V1.h"
#include "hpu/Dialect/Fhe/Fhe.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/SHA256.h"

#include <set>

using namespace llvm;
using namespace mlir;

namespace hpu::target {
namespace {

class Fingerprint {
public:
  void number(uint64_t value) {
    char bytes[8];
    support::endian::write64le(bytes, value);
    hash.update(StringRef(bytes, sizeof(bytes)));
  }

  void string(StringRef value) {
    number(value.size());
    hash.update(value);
  }

  void words(ArrayRef<uint32_t> values) {
    number(values.size());
    payload(values);
  }

  void payload(ArrayRef<uint32_t> values) {
    for (uint32_t word : values) {
      char bytes[4];
      support::endian::write32le(bytes, word);
      hash.update(StringRef(bytes, sizeof(bytes)));
    }
  }

  std::string finish() {
    auto bytes = hash.final();
    return toHex(bytes, /*LowerCase=*/true);
  }

private:
  SHA256 hash;
};

Error checkLayout(const Executable &exe) {
  if (exe.target.modTableLines != 4)
    return createStringError(
        "V1 requires a four-line modulus-table reservation");
  if (auto error = checkTarget(exe.target))
    return error;
  auto buffers = ArrayRef(exe.buffers);
  uint64_t nextOffset = 0;
  SmallVector<const Buffer *> ordered;
  for (const auto &buffer : buffers)
    ordered.push_back(&buffer);
  llvm::sort(ordered, [](const Buffer *lhs, const Buffer *rhs) {
    return lhs->offset < rhs->offset;
  });
  for (const auto *buffer : ordered) {
    bool reserved = buffer->kind == BufferKind::Scratch ||
                    buffer->kind == BufferKind::Output;
    bool invalidTable = buffer->kind == BufferKind::ModulusTable &&
                        (buffer->data.empty() || buffer->data.size() % 4 ||
                         buffer->data.front() == 0);
    if (buffer->offset != nextOffset || buffer->lines == 0 ||
        buffer->data.size() > uint64_t(buffer->lines) * wordsPerLine ||
        (reserved && !buffer->data.empty()) || invalidTable)
      return createStringError("invalid V1 allocation %s",
                               buffer->name.c_str());
    nextOffset += buffer->lines;
  }
  if (nextOffset != exe.imageLines || nextOffset == 0 ||
      exe.sources.size() != exe.instructions.size())
    return createStringError("incomplete V1 allocation or source map");
  llvm::SmallBitVector inputBindings(buffers.size());
  for (const auto &binding : exe.inputs) {
    if (binding.buffer >= buffers.size() ||
        buffers[binding.buffer].kind != BufferKind::Input ||
        binding.degree !=
            uint64_t(buffers[binding.buffer].lines) * wordsPerLine ||
        inputBindings.test(binding.buffer))
      return createStringError("invalid V1 input binding %s",
                               binding.name.c_str());
    inputBindings.set(binding.buffer);
  }
  for (auto [index, buffer] : llvm::enumerate(buffers))
    if (buffer.kind == BufferKind::Input && !inputBindings.test(index))
      return createStringError("missing V1 binding for input allocation %s",
                               buffer.name.c_str());
  return Error::success();
}

Expected<uint64_t> compareNodes(ArrayRef<poly::CkksSnapshot> actual,
                                ArrayRef<poly::CkksSnapshot> reference,
                                unsigned degree) {
  if (actual.size() != reference.size())
    return createStringError("CKKS oracle has %zu snapshots for %zu live nodes",
                             reference.size(), actual.size());

  uint64_t compared = 0;
  for (auto [got, want] : llvm::zip_equal(actual, reference)) {
    if (got.node != want.node || got.sourceOp != want.sourceOp ||
        got.family != want.family || got.level != want.level ||
        got.scale != want.scale ||
        got.components.size() != want.components.size())
      return createStringError("CKKS oracle metadata differs at node %lld (%s)",
                               static_cast<long long>(got.node),
                               got.sourceOp.c_str());
    for (auto [component, pair] :
         llvm::enumerate(llvm::zip_equal(got.components, want.components))) {
      const auto &[actualWords, expectedWords] = pair;
      if (actualWords.size() != expectedWords.size())
        return createStringError(
            "CKKS oracle word count differs at node %lld component %zu",
            static_cast<long long>(got.node), component);
      auto mismatch = std::mismatch(actualWords.begin(), actualWords.end(),
                                    expectedWords.begin());
      if (mismatch.first != actualWords.end()) {
        size_t index = mismatch.first - actualWords.begin();
        return createStringError(
            "CKKS oracle node %lld component %zu limb %zu k=%zu: "
            "expected %llu, got %llu",
            static_cast<long long>(got.node), component, index / degree,
            index % degree, static_cast<unsigned long long>(*mismatch.second),
            static_cast<unsigned long long>(*mismatch.first));
      }
      compared += actualWords.size();
    }
  }
  return compared;
}

json::Array parmsId(const CkksReference &reference, size_t level) {
  return json::Array(reference.levelIds[level - 1]);
}

json::Object describeParameters(fhe::ContextOp context,
                                const CkksReference &reference,
                                const Executable &exe) {
  json::Array groups, levels, hardwareModuli;
  unsigned first = 0;
  for (unsigned size : context.getDigitSizes()) {
    json::Array positions;
    for (unsigned q = first; q < first + size; ++q)
      positions.emplace_back(q);
    groups.emplace_back(std::move(positions));
    first += size;
  }
  for (size_t level = context.getQ().size(); level > 0; --level) {
    json::Array activeGroups;
    for (auto [index, group] : llvm::enumerate(groups)) {
      json::Array positions;
      for (const auto &item : *group.getAsArray())
        if (uint64_t(*item.getAsInteger()) < level)
          positions.push_back(item);
      if (!positions.empty())
        activeGroups.emplace_back(json::Object{
            {"key_index", index}, {"q_mod_ids", std::move(positions)}});
    }
    levels.emplace_back(
        json::Object{{"parms_id", parmsId(reference, level)},
                     {"chain_index", level - 1},
                     {"moduli", json::Array(context.getQ().take_front(level))},
                     {"keyswitch_groups", std::move(activeGroups)}});
  }
  for (const auto &buffer : exe.buffers)
    if (buffer.kind == BufferKind::ModulusTable)
      for (size_t offset = 0;
           offset < buffer.data.size() && buffer.data[offset]; offset += 4)
        hardwareModuli.emplace_back(buffer.data[offset]);

  return json::Object{
      {"scheme", "ckks"},
      {"poly_modulus_degree", reference.degree},
      {"security_level_bits", 0},
      {"plain_modulus", 0},
      {"key_moduli", json::Array(reference.moduli)},
      {"primitive_roots", json::Array(reference.roots)},
      {"hardware_moduli", std::move(hardwareModuli)},
      {"keyswitch",
       json::Object{{"algorithm", context.getKeyswitch().str()},
                    {"requested_digit_count", groups.size()},
                    {"digit_count", groups.size()},
                    {"data_modulus_count", context.getQ().size()},
                    {"special_moduli", json::Array(context.getP())},
                    {"groups", std::move(groups)}}},
      {"ntt_table_abi",
       json::Object{{"version", exe.target.nttDataAbi},
                    {"coefficient_order", "bit_reversed"},
                    {"external_coefficient_order", "natural"},
                    {"pre_twist_order", "bit_reversed"},
                    {"post_factor_order", "bit_reversed"},
                    {"stage_twiddle_order", "reference_loader_batch_lane"},
                    {"stage_twiddle_format", "hpu-twiddle-k8-v1"},
                    {"twiddle_chains", twiddleChains},
                    {"stage_parameter_lines", templateLines},
                    {"online_pmul_format", "hpu-pmul-online-k8-v1"},
                    {"online_pmul_parameter_lines", templateLines},
                    {"online_pmul_mode", 1},
                    {"online_pmul_parameter_bank_mask", 32},
                    {"canonical_ntt_layout", "reference_forward_layout"},
                    {"normalization", "explicit_post_pmul"},
                    {"twist_fused", false}}},
      {"levels", std::move(levels)}};
}

json::Object describeOperation(size_t index, StringRef id, StringRef kind,
                               json::Array inputs, fhe::CiphertextType type,
                               const CkksReference &reference) {
  return json::Object{
      {"id", id.str()},
      {"kind", kind.str()},
      {"inputs", std::move(inputs)},
      {"operation_index", index},
      {"output", "value_" + std::to_string(index)},
      {"exported", false},
      {"level", type.getLevel()},
      {"parms_id", parmsId(reference, type.getLevel())},
      {"component_count", type.getComponents()},
      {"key_family", type.getFamily().str()},
      {"scale", cast<FloatAttr>(type.getMetadata()).getValueAsDouble()},
      {"correction_factor", 1}};
}

} // namespace

std::string inputSha256(const KernelData &inputs) {
  SmallVector<StringRef> names;
  for (const auto &entry : inputs)
    names.push_back(entry.getKey());
  llvm::sort(names);
  Fingerprint digest;
  digest.number(names.size());
  for (StringRef name : names) {
    digest.string(name);
    digest.words(inputs.find(name)->second);
  }
  return digest.finish();
}

std::string v1::imageSha256(ArrayRef<uint32_t> image) {
  Fingerprint digest;
  digest.payload(image);
  return digest.finish();
}

std::string v1::artifactSha256(const CompiledKernel &kernel) {
  Fingerprint digest;
  const auto &exe = kernel.executable;
  for (const auto *module : {&kernel.source, &kernel.polynomialIR}) {
    std::string ir;
    raw_string_ostream out(ir);
    if (*module)
      module->get().print(out, OpPrintingFlags().enableDebugInfo());
    digest.string(ir);
  }
  digest.string(formatv("{0}", json::Value(targetJson(exe.target))).str());
  digest.number(exe.imageLines);
  digest.words(exe.instructions);
  digest.number(exe.buffers.size());
  for (const auto &buffer : exe.buffers) {
    digest.string(buffer.name);
    digest.number(static_cast<unsigned>(buffer.kind));
    digest.number(buffer.offset);
    digest.number(buffer.lines);
    digest.words(buffer.data);
  }
  for (const auto *bindings : {&exe.inputs, &exe.outputs}) {
    digest.number(bindings->size());
    for (const auto &binding : *bindings) {
      digest.string(binding.name);
      digest.string(binding.ring);
      digest.string(binding.polynomial);
      digest.string(
          formatv("{0}", json::Value(json::Object(binding.schemePort))).str());
      for (unsigned number :
           {binding.limb, binding.buffer, binding.degree, binding.modulus,
            binding.root, unsigned(binding.ntt), binding.position})
        digest.number(number);
    }
  }
  digest.number(exe.dma.size());
  for (const auto &dma : exe.dma)
    for (unsigned number : {dma.instruction, dma.buffer, dma.offset, dma.lines,
                            dma.object, dma.mask, unsigned(dma.store),
                            unsigned(dma.modOrRel), unsigned(dma.cp)})
      digest.number(number);
  digest.number(exe.sources.size());
  for (const auto &source : exe.sources) {
    digest.number(source.node);
    digest.string(source.location);
  }
  const auto &r = exe.resources;
  for (uint64_t count :
       {r.loadBytes, r.storeBytes, uint64_t(r.loads), uint64_t(r.stores),
        uint64_t(r.spillStores), uint64_t(r.reloads), uint64_t(r.peakObjects),
        uint64_t(r.peakRegularLines), uint64_t(r.peakSmallLines)})
    digest.number(count);
  return digest.finish();
}

Expected<V1Verification> verifyForPackageV1(const CompiledKernel &kernel,
                                            const BoundKernel &bound,
                                            const CkksReference &reference) {
  const auto &exe = kernel.executable;
  if (!kernel.source || !kernel.polynomialIR || exe.outputs.empty())
    return createStringError(
        "strict V1 delivery requires compiled CKKS source");
  if (auto error = checkLayout(exe))
    return error;
  auto entries = kernel.source.get().getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(entries))
    return createStringError("V1 CKKS requires a single source entry");
  auto entry = *entries.begin();
  if (!llvm::hasSingleElement(entry.getBody()) ||
      entry.getResultTypes().empty())
    return createStringError("V1 CKKS entry requires a ciphertext result");
  auto firstType =
      dyn_cast<fhe::CiphertextType>(entry.getResultTypes().front());
  auto context = firstType
                     ? SymbolTable::lookupNearestSymbolFrom<fhe::ContextOp>(
                           entry, firstType.getContextRef())
                     : fhe::ContextOp();
  if (!context || context.getScheme() != "ckks")
    return createStringError("strict V1 delivery requires a CKKS context");
  for (const auto *bindings : {&exe.inputs, &exe.outputs})
    for (const auto &binding : *bindings)
      if (binding.ring != context.getSymName() ||
          binding.degree != context.getDegree() || !binding.ntt)
        return createStringError(
            "V1 CKKS requires one context with NTT bindings");

  SmallVector<int64_t> moduli(context.getQ());
  llvm::append_range(moduli, context.getP());
  if (reference.degree != context.getDegree() ||
      ArrayRef(reference.moduli) != ArrayRef(moduli) ||
      ArrayRef(reference.roots) != context.getRoots() ||
      ArrayRef(reference.digitSizes) != context.getDigitSizes() ||
      reference.levelIds.size() != context.getQ().size())
    return createStringError(
        "CKKS oracle parameters differ from the compiled context");
  std::set<std::array<uint64_t, 4>> ids;
  for (const auto &id : reference.levelIds)
    if (id == std::array<uint64_t, 4>{} || !ids.insert(id).second)
      return createStringError(
          "CKKS oracle has invalid or duplicate level IDs");

  V1Verification verified;
  verified.inputHash = inputSha256(bound.inputs);
  if (verified.inputHash != reference.inputSha256)
    return createStringError(
        "CKKS oracle input SHA-256 differs from bound data");
  auto rebuilt = hpu::target::bind(exe, bound.inputs);
  if (!rebuilt)
    return rebuilt.takeError();
  if (rebuilt->initialImage != bound.initialImage)
    return createStringError(
        "bound image differs from inputs and zero-initialized allocations");

  auto evaluation = evaluate(kernel, bound.inputs);
  if (!evaluation)
    return evaluation.takeError();
  auto nodeWords =
      compareNodes(evaluation->ckksNodes, reference.nodes, reference.degree);
  if (!nodeWords)
    return nodeWords.takeError();
  verified.comparedNodeWords = *nodeWords;
  auto readback = replay(exe, bound.initialImage);
  if (!readback)
    return readback.takeError();

  // Recover application topology from the typed source and identify the
  // actual live operations by their stable source ordinals.
  llvm::DenseMap<Value, std::string> values;
  llvm::DenseMap<Value, size_t> valueOperations;
  llvm::DenseMap<int64_t, size_t> sourceOperations;
  llvm::DenseMap<Value, const poly::CkksSnapshot *> expectedNodes;
  json::Array operations, exports, inputBindings;
  for (BlockArgument arg : entry.getArguments())
    values[arg] = ("input/" + entry
                                  .getArgAttrOfType<StringAttr>(
                                      arg.getArgNumber(), "hpufhe.bind_name")
                                  .getValue())
                      .str();

  size_t nextNode = 0;
  for (auto [ordinal, op] :
       llvm::enumerate(entry.getBody().front().without_terminator())) {
    if (nextNode == reference.nodes.size() ||
        reference.nodes[nextNode].node != int64_t(ordinal))
      continue;
    auto &snapshot = reference.nodes[nextNode++];
    Value result = op.getResult(0);
    auto type = cast<fhe::CiphertextType>(result.getType());
    if (type.getContextRef() != firstType.getContextRef())
      return createStringError("V1 CKKS operations require one context");
    json::Array operands;
    for (Value input : op.getOperands())
      operands.emplace_back(values.lookup(input));
    size_t index = operations.size();
    std::string id = "node_" + std::to_string(ordinal);
    StringRef kind = op.getName().stripDialect();
    operations.emplace_back(describeOperation(
        index, id, kind, std::move(operands), type, reference));
    values[result] =
        operations.back().getAsObject()->getString("output")->str();
    sourceOperations[ordinal] = index;
    valueOperations[result] = index;
    expectedNodes[result] = &snapshot;
  }
  if (nextNode != reference.nodes.size())
    return createStringError(
        "CKKS oracle nodes do not correspond to source operations");

  StringMap<llvm::DenseMap<unsigned, size_t>> inputLimbs;
  for (auto [index, binding] : llvm::enumerate(exe.inputs)) {
    auto name = binding.schemePort.getString("name");
    auto component = binding.schemePort.getInteger("component");
    if (!name || !component)
      return createStringError("missing scheme identity for input %s",
                               binding.name.c_str());
    if (binding.schemePort.getString("kind") == "ciphertext")
      inputLimbs[*name][*component * context.getQ().size() + binding.limb] =
          index;
    inputBindings.emplace_back(
        json::Object{{"input", ("input/" + *name).str()},
                     {"binding", binding.name},
                     {"allocation_id", exe.buffers[binding.buffer].name},
                     {"modulus_index", binding.limb},
                     {"scheme_port", json::Object(binding.schemePort)}});
  }

  llvm::DenseMap<unsigned, size_t> physicalOutputs, forwardedInputs;
  llvm::DenseMap<unsigned, unsigned> storedAt;
  for (const auto &dma : exe.dma)
    if (dma.store)
      storedAt[dma.buffer] = dma.instruction;

  auto returned = cast<func::ReturnOp>(entry.getBody().front().getTerminator());
  size_t nextBinding = 0;
  std::string finalOutput;
  for (auto [resultIndex, value] : llvm::enumerate(returned.getOperands())) {
    auto type = cast<fhe::CiphertextType>(value.getType());
    unsigned level = type.getLevel(), components = type.getComponents();
    StringRef name =
        entry.getResultAttrOfType<StringAttr>(resultIndex, "hpufhe.export_name")
            .getValue();
    auto operationIt = valueOperations.find(value);
    if (operationIt == valueOperations.end()) {
      size_t index = operations.size();
      operations.emplace_back(describeOperation(
          index, "forward_" + std::to_string(index), "forward",
          json::Array{values.lookup(value)}, type, reference));
      valueOperations[value] = index;
    }
    size_t operation = valueOperations.lookup(value);
    auto &descriptor = *operations[operation].getAsObject();
    auto snapshot = expectedNodes.lookup(value);
    Value storageValue = value;
    while (auto view = storageValue.getDefiningOp<fhe::SetScaleOp>())
      storageValue = view.getInput();
    auto forwarded = dyn_cast<BlockArgument>(storageValue);
    size_t firstBinding = nextBinding;
    if (components * level > exe.outputs.size() - nextBinding)
      return createStringError("missing export bindings for %s",
                               name.str().c_str());

    std::optional<size_t> owner;
    for (unsigned index = 0; index < components * level; ++index) {
      unsigned component = index / level, limb = index % level;
      const auto &binding = exe.outputs[nextBinding++];
      auto &port = binding.schemePort;
      if (binding.buffer >= exe.buffers.size() || binding.limb != limb ||
          binding.modulus != moduli[limb] ||
          binding.root != reference.roots[limb] ||
          port.getString("name") != name ||
          port.getString("kind") != "ciphertext" ||
          port.getString("family") != type.getFamily() ||
          port.getInteger("component") != component ||
          port.getInteger("components") != components ||
          port.getInteger("level") != level ||
          port.getNumber("scale") != descriptor.getNumber("scale"))
        return createStringError("compiled CKKS export metadata differs for %s",
                                 binding.name.c_str());

      auto [output, added] =
          physicalOutputs.try_emplace(binding.buffer, operation);
      if (owner && *owner != output->second)
        return createStringError("inconsistent physical export alias for %s",
                                 name.str().c_str());
      owner = output->second;
      const auto &buffer = exe.buffers[binding.buffer];
      auto store = storedAt.find(binding.buffer);
      if (buffer.kind != BufferKind::Output || store == storedAt.end() ||
          uint64_t(buffer.lines) * wordsPerLine != binding.degree)
        return createStringError("missing physical output allocation for %s",
                                 binding.name.c_str());

      const Binding *forwardedInput = nullptr;
      if (forwarded) {
        auto inputName = entry
                             .getArgAttrOfType<StringAttr>(
                                 forwarded.getArgNumber(), "hpufhe.bind_name")
                             .getValue();
        auto logical = inputLimbs.find(inputName);
        unsigned position = component * context.getQ().size() + limb;
        if (logical == inputLimbs.end() || !logical->second.contains(position))
          return createStringError(
              "missing source limb for forwarded export %s",
              binding.name.c_str());
        forwardedInput = &exe.inputs[logical->second.lookup(position)];
        forwardedInputs.try_emplace(forwardedInput->buffer, operation);
      }

      std::vector<uint32_t> expected;
      if (snapshot) {
        const auto &words = snapshot->components[component];
        auto limbWords = ArrayRef(words).slice(size_t(limb) * binding.degree,
                                               binding.degree);
        expected.assign(limbWords.begin(), limbWords.end());
      } else {
        if (!forwardedInput)
          return createStringError("missing CKKS oracle node for export %s",
                                   binding.name.c_str());
        expected = bound.inputs.find(forwardedInput->name)->second;
      }

      auto math = evaluation->outputs.find(binding.polynomial);
      size_t start = size_t(binding.position) * binding.degree;
      if (math == evaluation->outputs.end() ||
          start + binding.degree > math->second.size())
        return createStringError("mathematical export %s has an invalid size",
                                 binding.name.c_str());
      auto mathWords = ArrayRef(math->second).slice(start, binding.degree);
      auto mathMismatch =
          std::mismatch(mathWords.begin(), mathWords.end(), expected.begin());
      if (mathMismatch.first != mathWords.end())
        return createStringError(
            "mathematical export %s component %u limb %u k=%zu: expected %u, "
            "got %llu",
            binding.name.c_str(), component, limb,
            size_t(mathMismatch.first - mathWords.begin()),
            *mathMismatch.second,
            static_cast<unsigned long long>(*mathMismatch.first));

      auto physical = packSpectrum(expected);
      auto observed = ArrayRef(*readback).slice(
          size_t(buffer.offset) * wordsPerLine, binding.degree);
      auto mismatch =
          std::mismatch(observed.begin(), observed.end(), physical.begin());
      if (mismatch.first != observed.end())
        return createStringError("instruction %u store for %s component %u "
                                 "limb %u physical word %zu: "
                                 "expected %u, got %u",
                                 store->second, binding.name.c_str(), component,
                                 limb,
                                 size_t(mismatch.first - observed.begin()),
                                 *mismatch.second, *mismatch.first);
      if (added) {
        verified.comparedOutputWords += physical.size();
        verified.golden.push_back(
            {firstBinding + index, operation, component, std::move(physical)});
      }
    }

    std::string goldenId = "step_" + std::to_string(*owner);
    auto &physical = *operations[*owner].getAsObject();
    physical["exported"] = true;
    physical["golden_object_id"] = goldenId;
    finalOutput = physical.getString("output")->str();
    exports.emplace_back(
        json::Object{{"id", name.str()},
                     {"value", descriptor.getString("output")->str()},
                     {"physical_output", finalOutput},
                     {"golden_object_id", goldenId},
                     {"scale", *descriptor.getNumber("scale")}});
  }
  if (nextBinding != exe.outputs.size())
    return createStringError("unexpected trailing CKKS export bindings");

  std::vector<std::set<unsigned>> workspaces(operations.size());
  for (const auto &dma : exe.dma) {
    const auto &buffer = exe.buffers[dma.buffer];
    if (buffer.kind == BufferKind::ModulusTable) {
      verified.dmaOperations.emplace_back();
      continue;
    }
    std::optional<size_t> operation;
    auto source = sourceOperations.find(exe.sources[dma.instruction].node);
    if (source != sourceOperations.end())
      operation = source->second;
    else if (auto found = physicalOutputs.find(dma.buffer);
             found != physicalOutputs.end())
      operation = found->second;
    else if (auto input = forwardedInputs.find(dma.buffer);
             input != forwardedInputs.end())
      operation = input->second;
    if (!operation)
      return createStringError("DMA at instruction %u has no CKKS source node",
                               dma.instruction);
    if (buffer.kind == BufferKind::Scratch)
      workspaces[*operation].insert(dma.buffer);
    verified.dmaOperations.push_back(operation);
  }
  for (auto [index, op] : llvm::enumerate(operations)) {
    json::Array names;
    for (unsigned buffer : workspaces[index])
      names.emplace_back(exe.buffers[buffer].name);
    (*op.getAsObject())["workspaces"] = std::move(names);
  }

  verified.parameters = describeParameters(context, reference, exe);
  verified.graph = json::Object{{"frontend", "hpufhe"},
                                {"operations", std::move(operations)},
                                {"final_output", finalOutput},
                                {"marked_outputs", std::move(exports)},
                                {"input_bindings", std::move(inputBindings)}};
  verified.artifactHash = v1::artifactSha256(kernel);
  verified.imageHash = v1::imageSha256(bound.initialImage);

  const auto &r = exe.resources;
  json::Array checks;
  for (StringRef check :
       {"seal_oracle_to_golden", "host_software_model_to_oracle",
        "host_instruction_model_to_oracle"})
    checks.emplace_back(
        json::Object{{"name", check}, {"required", true}, {"status", "pass"}});
  verified.report = json::Object{
      {"verification_schema_version", 1},
      {"overall_status", "pass"},
      {"oracle", "modified-SEAL Evaluator"},
      {"golden_source", "oracle ciphertext in HPU canonical NTT layout"},
      {"oracle_verified", true},
      {"golden_matches_oracle", true},
      {"seal_ciphertext_word_comparison", true},
      {"model", "hpupoly interpreter"},
      {"model_verified", true},
      {"raw_physical_words_equal", true},
      {"verified_limb_count", verified.golden.size()},
      {"compared_nodes", reference.nodes.size()},
      {"compared_node_words", verified.comparedNodeWords},
      {"checks", std::move(checks)},
      {"host_instruction_model_verified", true},
      {"host_instruction_model",
       json::Object{{"status", "pass"},
                    {"required", true},
                    {"verified", true},
                    {"executed_instructions", exe.instructions.size()},
                    {"compared_words", verified.comparedOutputWords},
                    {"ntt_contract", "raw_bit_reversed_coefficients"},
                    {"hardware_contract_verified", false}}},
      {"instruction_execution_verified", false},
      {"rtl_verified", false},
      {"hardware_verified", false},
      {"artifact_sha256", verified.artifactHash},
      {"input_sha256", verified.inputHash},
      {"initial_image_sha256", verified.imageHash},
      {"compiler_resources",
       json::Object{{"allocated_ddr_lines", exe.imageLines},
                    {"dma_count", exe.dma.size()},
                    {"dload_count", r.loads},
                    {"dstore_count", r.stores},
                    {"dload_bytes", r.loadBytes},
                    {"dstore_bytes", r.storeBytes},
                    {"dma_bytes", r.loadBytes + r.storeBytes},
                    {"spills", r.spillStores},
                    {"reloads", r.reloads},
                    {"peak_object_slots", r.peakObjects},
                    {"peak_regular_lines", r.peakRegularLines},
                    {"peak_small_lines", r.peakSmallLines}}}};
  return verified;
}

} // namespace hpu::target
