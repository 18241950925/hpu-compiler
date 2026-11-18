#ifndef HPU_TARGET_KERNEL_H
#define HPU_TARGET_KERNEL_H

#include "hpu/IR/Interpret.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"

#include <cstdint>
#include <string>
#include <vector>

namespace hpu::target {

struct TargetConfig {
  std::string isa = "hpu-objects64-v1.2";
  bool onlinePmul = false;
  uint32_t nttDataAbi = 4;
  uint32_t twiddleChains = 8;
  uint32_t modTableLines = 4;
  uint32_t ddrLines = 0;
};

llvm::Expected<TargetConfig> parseTarget(llvm::StringRef json);
llvm::json::Object targetJson(const TargetConfig &target);
mlir::DictionaryAttr targetAttr(mlir::MLIRContext *ctx,
                                const TargetConfig &target);

enum class BufferKind {
  Input,
  Output,
  Scratch,
  ModulusTable,
  Template,
  Constant
};
llvm::StringRef bufferKindName(BufferKind kind);

struct Buffer {
  std::string name;
  BufferKind kind;
  uint32_t offset;
  uint32_t lines;
  std::vector<uint32_t> data;
};

struct Binding {
  std::string name;
  std::string ring;
  unsigned limb;
  unsigned buffer;
  uint32_t degree;
  uint32_t modulus;
  uint32_t root;
  bool ntt;
  std::string polynomial;
  unsigned position;
  llvm::json::Object schemePort;
};

struct DmaRecord {
  unsigned instruction;
  unsigned buffer;
  uint32_t offset;
  uint32_t lines;
  unsigned object;
  unsigned mask;
  bool store;
  bool modOrRel;
  bool cp;
};

struct Source {
  int64_t node;
  std::string location;
};

struct ResourceReport {
  uint64_t loadBytes = 0;
  uint64_t storeBytes = 0;
  unsigned loads = 0;
  unsigned stores = 0;
  unsigned spillStores = 0;
  unsigned reloads = 0;
  unsigned peakObjects = 0;
  unsigned peakRegularLines = 0;
  unsigned peakSmallLines = 0;
};

struct Executable {
  TargetConfig target;
  uint32_t imageLines = 0;
  std::vector<Buffer> buffers;
  std::vector<Binding> inputs;
  std::vector<Binding> outputs;
  std::vector<uint32_t> instructions;
  std::vector<DmaRecord> dma;
  std::vector<Source> sources;
  ResourceReport resources;
};

/// The source and intermediate IR remain owned by the caller's MLIR context.
struct CompiledKernel {
  mlir::OwningOpRef<mlir::ModuleOp> source;
  mlir::OwningOpRef<mlir::ModuleOp> polynomialIR;
  mlir::OwningOpRef<mlir::ModuleOp> virtualIR;
  mlir::OwningOpRef<mlir::ModuleOp> allocatedIR;
  Executable executable;
};

mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>>
selectInstructions(mlir::ModuleOp poly, const TargetConfig &target);
mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>>
allocateObjects(mlir::ModuleOp virtualIR);
mlir::FailureOr<Executable> encodeCommands(mlir::ModuleOp allocatedIR);
mlir::FailureOr<CompiledKernel> compile(mlir::ModuleOp source,
                                        const TargetConfig &target);

/// Input arrays are natural coefficients or evaluations in increasing k.
using KernelData = llvm::StringMap<std::vector<uint32_t>>;

struct BoundKernel {
  KernelData inputs;
  std::vector<uint32_t> initialImage;
};

struct Verification {
  KernelData outputs;
  std::vector<uint32_t> readbackImage;
  std::vector<poly::CkksSnapshot> ckksNodes;
};

std::vector<uint32_t> staticImage(const Executable &executable);
llvm::Expected<BoundKernel> bind(const Executable &executable,
                                 const KernelData &inputs);
llvm::Expected<Verification> verify(const CompiledKernel &kernel,
                                    const BoundKernel &bound);

void registerTargetPasses();

} // namespace hpu::target

#endif
