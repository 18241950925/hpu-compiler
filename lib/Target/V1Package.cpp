#include "hpu/Target/Delivery.h"

#include "Ntt.h"
#include "V1.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"

#if __has_include("llvm/Support/VCSRevision.h")
#include "llvm/Support/VCSRevision.h"
#endif

#include <cerrno>
#include <cstdlib>

#ifdef __linux__
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/syscall.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <stdio.h>
#endif

using namespace llvm;

namespace hpu::target {
namespace {

std::string littleEndian(ArrayRef<uint32_t> words) {
  std::string bytes(words.size() * sizeof(uint32_t), '\0');
  for (auto [index, word] : llvm::enumerate(words))
    support::endian::write32le(bytes.data() + index * sizeof(uint32_t), word);
  return bytes;
}

uint64_t fnv1a(StringRef bytes) {
  uint64_t hash = UINT64_C(14695981039346656037);
  for (unsigned char byte : bytes.bytes())
    hash = (hash ^ byte) * UINT64_C(1099511628211);
  return hash;
}

std::string programStem(const CompiledKernel &kernel) {
  auto entry = *kernel.source.get().getOps<mlir::func::FuncOp>().begin();
  auto stem = entry.getName().str();
  if (stem.empty())
    return "application";
  for (auto &c : stem)
    if (!llvm::isAlnum(c) && c != '_')
      c = '_';
  if (llvm::isDigit(stem.front()))
    stem.insert(stem.begin(), '_');
  return stem;
}

json::Object descriptor(StringRef stem) {
  std::string base = ("program/" + stem).str();
  return json::Object{
      {"schema", "hpu-application-package"},
      {"schema_version", 1},
      {"scheme", "ckks"},
      {"case_name", stem},
      {"word_bits", 32},
      {"line_words", wordsPerLine},
      {"line_bytes", bytesPerLine},
      {"byte_order", "little-endian"},
      {"program_asm", base + ".asm"},
      {"program_inst32", base + ".inst32"},
      {"program_cmd26", base + ".cmd26"},
      {"program_source", base + ".c"},
      {"program_header", base + ".h"},
      {"dma_relocation_manifest", "program/dma_relocation_manifest.csv"},
      {"image", "memory/hpu_mem_image.u32.bin"},
      {"line_map", "memory/line_map.csv"},
      {"memory_manifest", "memory/memory_manifest.csv"},
      {"memory_abi", "memory/abi.json"},
      {"memory_config", "memory/hpu_mem_config.json"},
      {"parameters", "metadata/parameters.json"},
      {"operation_graph", "metadata/operation_graph.json"},
      {"golden_manifest", "golden/golden_manifest.csv"},
      {"oracle_report", "oracle/report.json"}};
}

json::Object memoryAbi(const TargetConfig &target) {
  return json::Object{{"schema", "hpu-dma-abi"},
                      {"schema_version", 1},
                      {"instruction_isa", target.isa},
                      {"object_slots", 64},
                      {"allocation_granule_lines", 128},
                      {"mod_table_lines", target.modTableLines},
                      {"stage_parameter_mod", 0},
                      {"stage_parameter_bank_mask", 32},
                      {"default_cp", 0},
                      {"dma_cache_policy", "twiddle_loads_only"},
                      {"dma_format", "mod_rel_cp"},
                      {"dload_mask_scope", "load_only"},
                      {"dstore_rel0_retains", true},
                      {"rs1", "x10"},
                      {"rs2", "x11"},
                      {"word_bits", 32},
                      {"line_words", wordsPerLine},
                      {"line_bytes", bytesPerLine},
                      {"byte_order", "little-endian"},
                      {"stage_twiddle_format", "hpu-twiddle-k8-v1"},
                      {"twiddle_chains", target.twiddleChains},
                      {"stage_parameter_lines", templateLines},
                      {"online_pmul_format", "hpu-pmul-online-k8-v1"},
                      {"online_pmul_parameter_lines", templateLines},
                      {"online_pmul_mode", 1},
                      {"online_pmul_parameter_bank_mask", 32}};
}

StringRef envOr(const char *name, StringRef fallback) {
  const char *value = std::getenv(name);
  return value && *value ? StringRef(value) : fallback;
}

json::Object buildProvenance() {
#ifdef LLVM_REVISION
  constexpr auto llvmRevision = LLVM_REVISION;
#else
  constexpr auto llvmRevision = "unknown";
#endif
  return json::Object{
      {"schema", "hpu-application-package-build"},
      {"schema_version", 1},
      {"repository", "hpu-compiler"},
      {"commit", envOr("HPU_DELIVERY_COMMIT", HPU_COMPILER_REVISION)},
      {"worktree_state",
       envOr("HPU_DELIVERY_WORKTREE_STATE", HPU_COMPILER_WORKTREE)},
      {"llvm_version", LLVM_VERSION_STRING},
      {"llvm_revision", llvmRevision},
      {"cxx_compiler", HPU_COMPILER_CXX},
      {"inline_asm_baseline", "6375da38ea34e7543ae3b12ae5dabb6c81633ce0"}};
}

std::string renderJson(const json::Object &object) {
  return formatv("{0:2}\n", json::Value(json::Object(object))).str();
}

StringRef memoryKind(const Buffer &buffer, const Binding *input) {
  switch (buffer.kind) {
  case BufferKind::Input:
    return input->schemePort.getString("kind") == "relin_key" ? "evaluation_key"
                                                              : "ciphertext";
  case BufferKind::Output:
    return "output";
  case BufferKind::Scratch:
    return "workspace";
  case BufferKind::ModulusTable:
    return "modulus_table";
  case BufferKind::Template:
    return "twiddle";
  case BufferKind::Constant:
    return "constant";
  }
  llvm_unreachable("unknown allocation kind");
}

void renderMemory(const Executable &exe, ArrayRef<uint32_t> image,
                  v1::Files &files) {
  auto &bytes = files["memory/hpu_mem_image.u32.bin"];
  bytes = littleEndian(image);
  raw_string_ostream lines(files["memory/line_map.csv"]);
  raw_string_ostream memory(files["memory/memory_manifest.csv"]);
  constexpr StringRef fields =
      "allocation_id,kind,read_only,line_offset,line_count,payload_words,"
      "padded_words,initialization";
  lines << fields << '\n';
  memory << fields << ",payload_fnv1a64,padded_fnv1a64\n";

  std::vector<const Binding *> inputs(exe.buffers.size());
  for (const auto &binding : exe.inputs)
    inputs[binding.buffer] = &binding;
  SmallVector<unsigned> byOffset;
  for (auto [index, buffer] : llvm::enumerate(exe.buffers))
    byOffset.push_back(index);
  llvm::sort(byOffset, [&](unsigned lhs, unsigned rhs) {
    return exe.buffers[lhs].offset < exe.buffers[rhs].offset;
  });
  for (unsigned index : byOffset) {
    const auto &buffer = exe.buffers[index];
    bool readOnly =
        buffer.kind != BufferKind::Scratch && buffer.kind != BufferKind::Output;
    size_t paddedWords = size_t(buffer.lines) * wordsPerLine;
    size_t payloadWords =
        buffer.data.empty() ? paddedWords : buffer.data.size();
    if (buffer.kind == BufferKind::ModulusTable) {
      // Four words per modulus, followed by zero entries through the last line.
      while (payloadWords > 0 && buffer.data[payloadWords - 4] == 0)
        payloadWords -= 4;
    }
    std::string row;
    raw_string_ostream out(row);
    out << buffer.name << ',' << memoryKind(buffer, inputs[index]) << ','
        << (readOnly ? "true" : "false") << ',' << buffer.offset << ','
        << buffer.lines << ',' << payloadWords << ',' << paddedWords << ','
        << (readOnly ? "payload" : "zero_reserved");
    auto padded = StringRef(bytes).substr(size_t(buffer.offset) * bytesPerLine,
                                          paddedWords * sizeof(uint32_t));
    auto payload = padded.take_front(payloadWords * sizeof(uint32_t));
    lines << row << '\n';
    memory << row << ',' << format_hex(fnv1a(payload), 18) << ','
           << format_hex(fnv1a(padded), 18) << '\n';
  }
  files["memory/hpu_mem_config.json"] = renderJson(json::Object{
      {"capacity_lines", exe.imageLines}, {"used_lines", exe.imageLines}});
  files["memory/abi.json"] = renderJson(memoryAbi(exe.target));
}

void renderFileManifest(v1::Files &files) {
  std::string manifest;
  raw_string_ostream out(manifest);
  out << "path,role,bytes,fnv1a64\n";
  for (const auto &[path, bytes] : files) {
    StringRef role = path == "package.json" ? "package_descriptor"
                                            : StringRef(path).split('/').first;
    out << path << ',' << role << ',' << bytes.size() << ','
        << format_hex(fnv1a(bytes), 18) << '\n';
  }
  files["provenance/files.csv"] = std::move(manifest);
}

Error writeFile(StringRef staging, StringRef name, StringRef bytes) {
  SmallString<256> path(staging);
  sys::path::append(path, name);
  if (auto error = sys::fs::create_directories(sys::path::parent_path(path)))
    return createFileError(path, error);
  std::error_code error;
  raw_fd_ostream out(path, error, sys::fs::OF_None);
  if (error)
    return createFileError(path, error);
  out << bytes;
  out.close();
  error = out.error();
  if (error) {
    out.clear_error();
    return createFileError(path, error);
  }
  return Error::success();
}

Error runValidator(StringRef validator, StringRef staging) {
  auto program = sys::findProgramByName(validator);
  if (!program)
    return createFileError(validator, program.getError());
  std::string detail;
  int status = sys::ExecuteAndWait(*program, {*program, staging}, std::nullopt,
                                   {}, 0, 0, &detail);
  if (status != 0)
    return createStringError("V1 validator exited with status %d%s%s", status,
                             detail.empty() ? "" : ": ", detail.c_str());
  return Error::success();
}

Expected<std::string> makeStaging(StringRef target) {
#if defined(__linux__) || defined(__APPLE__)
  auto parent = sys::path::parent_path(target);
  if (auto error = sys::fs::create_directories(parent))
    return createFileError(parent, error);
  auto path = (Twine(target) + ".staging-XXXXXX").str();
  if (::mkdtemp(path.data()))
    return path;
  return createFileError(target,
                         std::error_code(errno, std::generic_category()));
#else
  return createFileError(
      target, std::make_error_code(std::errc::operation_not_supported));
#endif
}

std::error_code publish(StringRef staging, StringRef destination) {
#if defined(__linux__) && defined(SYS_renameat2)
  if (syscall(SYS_renameat2, AT_FDCWD, staging.str().c_str(), AT_FDCWD,
              destination.str().c_str(), RENAME_NOREPLACE) == 0)
    return {};
#elif defined(__APPLE__)
  if (renamex_np(staging.str().c_str(), destination.str().c_str(),
                 RENAME_EXCL) == 0)
    return {};
#else
  return std::make_error_code(std::errc::operation_not_supported);
#endif
  return std::error_code(errno, std::generic_category());
}

} // namespace

Error writePackageV1(const CompiledKernel &kernel, const BoundKernel &bound,
                     const V1Verification &checked, StringRef destination,
                     StringRef validator) {
  if (checked.artifactHash != v1::artifactSha256(kernel))
    return createStringError(
        "V1 verification is for a different compiled artifact");
  if (checked.inputHash != inputSha256(bound.inputs) ||
      checked.imageHash != v1::imageSha256(bound.initialImage))
    return createStringError(
        "V1 verification is for different bound inputs or image");
  if (destination.empty() || validator.empty())
    return createStringError(
        "V1 delivery requires a destination and validator");

  SmallString<256> target(destination);
  if (auto error = sys::fs::make_absolute(target))
    return createFileError(destination, error);
  sys::path::remove_dots(target);
  sys::fs::file_status status;
  if (auto error = sys::fs::status(target, status, /*follow=*/false)) {
    if (error != std::errc::no_such_file_or_directory)
      return createFileError(target, error);
  } else if (sys::fs::exists(status)) {
    return createFileError(target,
                           std::make_error_code(std::errc::file_exists));
  }

  const auto &exe = kernel.executable;
  auto stem = programStem(kernel);
  v1::Files files;
  files["package.json"] = renderJson(descriptor(stem));
  if (auto error =
          v1::renderProgram(exe, stem, checked.dmaOperations,
                            *checked.graph.getArray("operations"), files))
    return error;
  renderMemory(exe, bound.initialImage, files);
  files["metadata/parameters.json"] = renderJson(checked.parameters);
  files["metadata/operation_graph.json"] = renderJson(checked.graph);
  files["oracle/report.json"] = renderJson(checked.report);
  files["provenance/build.json"] = renderJson(buildProvenance());

  raw_string_ostream goldenManifest(files["golden/golden_manifest.csv"]);
  goldenManifest << "object_id,component,modulus_id,modulus,domain,path,"
                    "line_offset,line_count,payload_words,padded_words,"
                    "payload_fnv1a64,padded_fnv1a64\n";
  for (const auto &golden : checked.golden) {
    const auto &binding = exe.outputs[golden.binding];
    const auto &buffer = exe.buffers[binding.buffer];
    std::string object = "step_" + std::to_string(golden.operation);
    std::string path = "golden/objects/" + object + "/c" +
                       std::to_string(golden.component) + "/mod" +
                       std::to_string(binding.limb) + ".u32.bin";
    size_t padded = size_t(buffer.lines) * wordsPerLine;
    auto bytes = littleEndian(golden.words);
    uint64_t payloadHash = fnv1a(bytes);
    bytes.resize(padded * sizeof(uint32_t), '\0');
    goldenManifest << object << ',' << golden.component << ',' << binding.limb
                   << ',' << binding.modulus << ",canonical_ntt_physical,"
                   << path << ',' << buffer.offset << ',' << buffer.lines << ','
                   << golden.words.size() << ',' << padded << ','
                   << format_hex(payloadHash, 18) << ','
                   << format_hex(fnv1a(bytes), 18) << '\n';
    files[path] = std::move(bytes);
  }
  renderFileManifest(files);

  auto staging = makeStaging(target);
  if (!staging)
    return staging.takeError();
  auto cleanup =
      make_scope_exit([&] { sys::fs::remove_directories(*staging); });
  for (const auto &[path, bytes] : files)
    if (auto error = writeFile(*staging, path, bytes))
      return error;
  if (auto error = runValidator(validator, *staging))
    return error;
  if (auto error = publish(*staging, target))
    return createFileError(target, error);
  cleanup.release();
  return Error::success();
}

} // namespace hpu::target
