#include "hpu/IR/Program.h"
#include "hpu/Target/Delivery.h"
#include "hpu/Target/Kernel.h"

#include "mlir/IR/AsmState.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SourceMgr.h"

using namespace llvm;
using namespace hpu::target;

namespace {

cl::opt<std::string> sourcePath(cl::Positional, cl::Required,
                                cl::desc("<polynomial or CKKS MLIR>"));
cl::opt<std::string> targetPath("target", cl::Required,
                                cl::desc("Target configuration JSON"));
cl::opt<std::string> outputPath("o", cl::Required,
                                cl::desc("New output directory"));
cl::list<std::string>
    inputFiles("input",
               cl::desc("Bind name=file with natural-order u32le data"));
cl::opt<bool> emitIr("emit-ir", cl::desc("Include virtual and allocated MLIR"));
cl::opt<bool> packageV1("package-v1", cl::desc("Publish a strict CKKS V1 package"));
cl::opt<std::string> referencePath(
    "reference", cl::desc("Independent CKKS oracle manifest for V1 delivery"));
cl::opt<std::string> validator(
    "validator", cl::init("hpu_validate_package"),
    cl::desc("Path or executable name of the V1 package validator"));

Expected<KernelData> readInputs() {
  KernelData inputs;
  for (const auto &entry : inputFiles) {
    auto [name, path] = StringRef(entry).split('=');
    if (name.empty() || path.empty())
      return createStringError("--input expects name=file");
    if (inputs.contains(name))
      return createStringError("duplicate --input %s", name.str().c_str());
    auto file = MemoryBuffer::getFile(path, /*IsText=*/false);
    if (!file)
      return createFileError(path, file.getError());
    auto bytes = (*file)->getBuffer();
    if (bytes.size() % sizeof(uint32_t))
      return createStringError("input %s size is not a multiple of four bytes",
                               name.str().c_str());
    auto &words = inputs[name];
    for (size_t i = 0; i < bytes.size(); i += sizeof(uint32_t))
      words.push_back(support::endian::read32le(bytes.data() + i));
  }
  return inputs;
}

json::Array bindings(const std::vector<Binding> &values,
                     const std::vector<Buffer> &buffers) {
  json::Array result;
  for (const auto &value : values) {
    json::Object row{
        {"name", value.name},
        {"ring", value.ring},
        {"limb", value.limb},
        {"buffer", buffers[value.buffer].name},
        {"degree", value.degree},
        {"modulus", value.modulus},
        {"root", value.root},
        {"domain", value.ntt ? "ntt" : "coeff"},
        {"physical_layout", value.ntt ? "ntt_physical" : "coeff_br"},
        {"polynomial", value.polynomial},
        {"position", value.position}};
    if (!value.schemePort.empty())
      row["scheme_port"] = json::Object(value.schemePort);
    result.emplace_back(std::move(row));
  }
  return result;
}

json::Value manifest(const Executable &program, bool verified) {
  json::Array buffers, dma, sources;
  for (const auto &buffer : program.buffers)
    buffers.emplace_back(json::Object{{"name", buffer.name},
                                      {"kind", bufferKindName(buffer.kind)},
                                      {"offset", buffer.offset},
                                      {"lines", buffer.lines}});
  for (const auto &record : program.dma)
    dma.emplace_back(
        json::Object{{"instruction", record.instruction},
                     {"buffer", program.buffers[record.buffer].name},
                     {"offset", record.offset},
                     {"lines", record.lines},
                     {"object", record.object},
                     {"direction", record.store ? "store" : "load"},
                     {"mask", record.mask},
                     {record.store ? "rel" : "mod", record.modOrRel},
                     {"cp", record.cp}});
  for (auto [index, source] : llvm::enumerate(program.sources))
    sources.emplace_back(json::Object{{"instruction", index},
                                      {"node", source.node},
                                      {"location", source.location}});

  const auto &r = program.resources;
  return json::Object{
      {"format", "hpu-standalone-kernel"},
      {"target", targetJson(program.target)},
      {"instruction_file", "program.inst32"},
      {"initial_image", "memory.bin"},
      {"line_bytes", 256},
      {"image_lines", program.imageLines},
      {"dma_registers", json::Object{{"offset", "x10"}, {"length", "x11"}}},
      {"buffers", std::move(buffers)},
      {"dma", std::move(dma)},
      {"sources", std::move(sources)},
      {"inputs", bindings(program.inputs, program.buffers)},
      {"outputs", bindings(program.outputs, program.buffers)},
      {"host_instruction_model_verified", verified},
      {"resources", json::Object{{"instructions", program.instructions.size()},
                                 {"loads", r.loads},
                                 {"stores", r.stores},
                                 {"load_bytes", r.loadBytes},
                                 {"store_bytes", r.storeBytes},
                                 {"spill_stores", r.spillStores},
                                 {"reloads", r.reloads},
                                 {"peak_objects", r.peakObjects},
                                 {"peak_regular_lines", r.peakRegularLines},
                                 {"peak_small_lines", r.peakSmallLines}}}};
}

Error writeFile(StringRef name, function_ref<void(raw_ostream &)> write) {
  SmallString<256> path(outputPath.getValue());
  sys::path::append(path, name);
  std::error_code error;
  raw_fd_ostream out(path, error, sys::fs::OF_None);
  if (error)
    return createFileError(path, error);
  write(out);
  out.close();
  error = out.error();
  if (error) {
    out.clear_error();
    return createFileError(path, error);
  }
  return Error::success();
}

Error writeWords(StringRef name, ArrayRef<uint32_t> words) {
  return writeFile(name, [&](raw_ostream &out) {
    for (uint32_t word : words) {
      char data[4];
      support::endian::write32le(data, word);
      out.write(data, sizeof(data));
    }
  });
}

Error writeKernel(const CompiledKernel &kernel, ArrayRef<uint32_t> image,
                  const Verification *checked) {
  // Reserve a new destination after compilation and verification succeeded.
  if (auto error = sys::fs::create_directory(outputPath.getValue(),
                                             /*IgnoreExisting=*/false))
    return createFileError(outputPath.getValue(), error);
  auto cleanup = make_scope_exit(
      [&] { sys::fs::remove_directories(outputPath.getValue()); });
  const auto &program = kernel.executable;
  if (auto error = writeWords("program.inst32", program.instructions))
    return error;
  if (auto error = writeWords("memory.bin", image))
    return error;
  if (checked)
    if (auto error = writeWords("readback.bin", checked->readbackImage))
      return error;
  if (emitIr) {
    mlir::OpPrintingFlags flags;
    flags.enableDebugInfo();
    if (kernel.polynomialIR)
      if (auto error = writeFile("polynomial.mlir", [&](raw_ostream &out) {
            kernel.polynomialIR.get()->print(out, flags);
            out << '\n';
          }))
        return error;
    if (auto error = writeFile("virtual.mlir", [&](raw_ostream &out) {
          kernel.virtualIR.get()->print(out, flags);
          out << '\n';
        }))
      return error;
    if (auto error = writeFile("allocated.mlir", [&](raw_ostream &out) {
          kernel.allocatedIR.get()->print(out, flags);
          out << '\n';
        }))
      return error;
  }
  if (auto error = writeFile("manifest.json", [&](raw_ostream &out) {
        out << formatv("{0:2}\n", manifest(program, checked != nullptr));
      }))
    return error;
  cleanup.release();
  return Error::success();
}

int fail(Error error) {
  logAllUnhandledErrors(std::move(error), errs(), "hpu-compile: ");
  return 1;
}

} // namespace

int main(int argc, char **argv) {
  InitLLVM init(argc, argv);
  cl::ParseCommandLineOptions(argc, argv,
                              "Compile a polynomial or hpufhe program for HPU\n");
  if (packageV1 && (referencePath.empty() || inputFiles.empty() || emitIr))
    return fail(createStringError(
        "--package-v1 requires --reference and --input. Use --emit-ir with a flat compile"));
  if (!packageV1 && (!referencePath.empty() || validator.getNumOccurrences()))
    return fail(createStringError("--reference and --validator require --package-v1"));
  auto config = MemoryBuffer::getFile(targetPath.getValue());
  if (!config)
    return fail(createFileError(targetPath.getValue(), config.getError()));
  auto target = parseTarget((*config)->getBuffer());
  if (!target)
    return fail(target.takeError());

  mlir::DialectRegistry registry;
  hpu::registerDialects(registry);
  mlir::MLIRContext context(registry);
  SourceMgr source;
  auto file = MemoryBuffer::getFileOrSTDIN(sourcePath.getValue());
  if (!file)
    return fail(createFileError(sourcePath.getValue(), file.getError()));
  source.AddNewSourceBuffer(std::move(*file), SMLoc());
  auto module = mlir::parseSourceFile<mlir::ModuleOp>(
      source, mlir::ParserConfig(&context));
  if (!module)
    return 1;
  auto kernel = compile(*module, *target);
  if (mlir::failed(kernel))
    return 1;

  std::optional<BoundKernel> bound;
  if (!inputFiles.empty()) {
    auto inputs = readInputs();
    if (!inputs)
      return fail(inputs.takeError());
    auto result = hpu::target::bind(kernel->executable, *inputs);
    if (!result)
      return fail(result.takeError());
    bound = std::move(*result);
  }

  if (packageV1) {
    auto reference = readCkksReference(referencePath.getValue());
    if (!reference)
      return fail(reference.takeError());
    auto checked = verifyForPackageV1(*kernel, *bound, *reference);
    if (!checked)
      return fail(checked.takeError());
    if (auto error = writePackageV1(*kernel, *bound, *checked,
                                    outputPath.getValue(), validator.getValue()))
      return fail(std::move(error));
    outs() << "Published V1 package " << outputPath.getValue() << " with "
           << checked->nodeWords() << " oracle node words and "
           << checked->outputWords() << " verified readback words\n";
    return 0;
  }

  std::vector<uint32_t> image;
  std::optional<Verification> checked;
  if (!bound) {
    image = staticImage(kernel->executable);
  } else {
    auto result = verify(*kernel, *bound);
    if (!result)
      return fail(result.takeError());
    image = std::move(bound->initialImage);
    checked = std::move(*result);
  }
  if (auto error = writeKernel(*kernel, image, checked ? &*checked : nullptr))
    return fail(std::move(error));
  const auto &r = kernel->executable.resources;
  outs() << kernel->executable.instructions.size() << " instructions, "
         << r.loadBytes + r.storeBytes << " DMA bytes";
  if (checked)
    outs() << ", host instruction model verified";
  outs() << '\n';
  return 0;
}
