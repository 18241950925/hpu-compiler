#include "hpu/Target/Delivery.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"

#include <cmath>

using namespace llvm;

namespace hpu::target {
namespace {

struct NodeFile {
  int64_t node = -1;
  std::string operation;
  std::string family;
  uint64_t level = 0;
  double scale = 0;
  std::vector<std::string> components;
};

bool fromJSON(const json::Value &json, NodeFile &node, json::Path path) {
  json::ObjectMapper object(json, path);
  return object && object.map("node", node.node) &&
         object.map("operation", node.operation) &&
         object.map("family", node.family) && object.map("level", node.level) &&
         object.map("scale", node.scale) &&
         object.map("components", node.components);
}

struct ReferenceFile {
  std::string schema;
  uint64_t version = 0;
  uint64_t degree = 0;
  CkksReference reference;
  std::vector<std::vector<uint64_t>> levels;
  std::vector<NodeFile> nodes;
};

bool fromJSON(const json::Value &json, ReferenceFile &file, json::Path path) {
  json::ObjectMapper object(json, path);
  return object && object.map("schema", file.schema) &&
         object.map("schema_version", file.version) &&
         object.map("input_sha256", file.reference.inputSha256) &&
         object.map("degree", file.degree) &&
         object.map("key_moduli", file.reference.moduli) &&
         object.map("roots", file.reference.roots) &&
         object.map("digit_sizes", file.reference.digitSizes) &&
         object.map("level_parms_ids", file.levels) &&
         object.map("nodes", file.nodes);
}

Expected<poly::Words> readWords(StringRef filename, size_t count) {
  auto file = MemoryBuffer::getFile(filename, /*IsText=*/false);
  if (!file)
    return createFileError(filename, file.getError());
  auto bytes = (*file)->getBuffer();
  if (bytes.size() != count * sizeof(uint32_t))
    return createFileError(
        filename,
        createStringError("oracle component needs %zu u32le words", count));
  poly::Words words(count);
  for (auto [index, word] : llvm::enumerate(words))
    word = support::endian::read32le(bytes.data() + index * sizeof(uint32_t));
  return words;
}

} // namespace

Expected<CkksReference> readCkksReference(StringRef path) {
  auto manifest = MemoryBuffer::getFile(path);
  if (!manifest)
    return createFileError(path, manifest.getError());
  auto file = json::parse<ReferenceFile>((*manifest)->getBuffer());
  if (!file)
    return createFileError(path, file.takeError());
  if (file->schema != "hpu-ckks-modified-seal-reference" || file->version != 1)
    return createFileError(
        path, createStringError("unsupported CKKS oracle manifest schema"));

  auto &reference = file->reference;
  if (file->degree < 128 || file->degree > 65536 ||
      (file->degree & (file->degree - 1)) != 0 ||
      reference.inputSha256.size() != 64 ||
      !llvm::all_of(reference.inputSha256, llvm::isHexDigit))
    return createFileError(
        path, createStringError("invalid oracle degree or input SHA-256"));
  reference.degree = file->degree;
  for (const auto &level : file->levels) {
    if (level.size() != 4)
      return createFileError(
          path,
          createStringError("oracle level parms_id needs four uint64 words"));
    std::array<uint64_t, 4> id;
    llvm::copy(level, id.begin());
    reference.levelIds.push_back(id);
  }

  for (const auto &node : file->nodes) {
    if (node.node < 0 || node.level == 0 ||
        node.level > reference.levelIds.size() ||
        node.level > reference.moduli.size() || node.components.empty() ||
        !std::isfinite(node.scale) || node.scale <= 0)
      return createFileError(
          path, createStringError("invalid CKKS oracle metadata at node %lld",
                                  static_cast<long long>(node.node)));
    poly::CkksSnapshot snapshot{node.node,   node.operation,
                                node.family, unsigned(node.level),
                                node.scale,  {}};
    for (StringRef component : node.components) {
      if (component.empty() || component.contains('\0'))
        return createFileError(
            path, createStringError("invalid oracle component path"));
      SmallString<256> filename;
      if (!sys::path::is_absolute(component))
        filename = sys::path::parent_path(path);
      sys::path::append(filename, component);
      auto words = readWords(filename, size_t(node.level) * reference.degree);
      if (!words)
        return words.takeError();
      snapshot.components.push_back(std::move(*words));
    }
    reference.nodes.push_back(std::move(snapshot));
  }
  return std::move(reference);
}

} // namespace hpu::target
