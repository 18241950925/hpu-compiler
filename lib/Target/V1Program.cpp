#include "V1.h"

#include "Instruction.h"
#include "Ntt.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <bitset>

using namespace llvm;

namespace hpu::target::v1 {
namespace {

std::string assembly(Instruction inst) {
  std::string line;
  raw_string_ostream out(line);
  switch (inst.opcode) {
  case Opcode::Add:
  case Opcode::Sub:
  case Opcode::Mul:
  case Opcode::MulOnline:
  case Opcode::Copy:
    out << ((inst.opcode == Opcode::Copy || inst.opcode == Opcode::MulOnline)
                ? "pmul"
                : opcodeName(inst.opcode))
        << " p" << inst.dst << ", p" << inst.lhs << ", ";
    if (inst.opcode == Opcode::Copy)
      out << '1';
    else
      out << 'p' << inst.rhs;
    if (inst.opcode == Opcode::MulOnline)
      out << ", 1";
    break;
  case Opcode::Ntt:
  case Opcode::Intt:
    out << opcodeName(inst.opcode) << " p" << inst.dst << ", p" << inst.rhs
        << ", " << inst.index << ", 0, 0";
    break;
  case Opcode::ModLd:
    out << "pmodld " << inst.index;
    break;
  case Opcode::Sync:
    out << "psync";
    break;
  case Opcode::Free:
    out << "pfree p" << inst.dst;
    break;
  case Opcode::Load:
  case Opcode::Store:
    out << opcodeName(inst.opcode) << " x10, x11, p" << inst.dst << ", "
        << inst.modOrRel << ", " << inst.cp;
    if (inst.opcode == Opcode::Load)
      out << ", " << inst.mask;
    break;
  }
  return line;
}

void renderHeader(raw_ostream &out, StringRef stem, StringRef prefix,
                  size_t dmaCount) {
  out << "#ifndef " << prefix << "_H\n#define " << prefix << "_H\n"
      << R"(
#include <stddef.h>
#include <stdint.h>

#ifndef HPU_DMA_SPAN_T_DEFINED
#define HPU_DMA_SPAN_T_DEFINED
typedef struct hpu_dma_span {
    uint32_t line_offset;
    uint32_t line_count;
} hpu_dma_span_t;
#endif

#ifdef __cplusplus
extern "C" {
#endif

)"
      << "enum { " << prefix << "_DMA_COUNT = " << dmaCount << " };\n"
      << "int hpu_program_" << stem
      << "(const hpu_dma_span_t *spans, size_t span_count);\n\n"
      << "int hpu_run_" << stem << "(void);\n\n"
      << "#ifdef __cplusplus\n}\n#endif\n\n#endif\n";
}

void beginDynamicWrapper(raw_ostream &out, StringRef stem, StringRef prefix,
                         uint32_t lines) {
  out << "/* Generated file: fixed HPU instruction words plus per-DMA "
         "relocation. */\n"
      << "#include \"" << stem << ".h\"\n\n"
      << "#define HPU_MEM_LINE_COUNT UINT64_C(" << lines << ")\n"
      << "enum { HPU_SMALL_BANK_LINE_COUNT = 32 };\n\n"
      << "int hpu_program_" << stem
      << "(const hpu_dma_span_t *spans, size_t span_count) {\n"
      << "    if (span_count != " << prefix
      << R"(_DMA_COUNT || (span_count != 0 && spans == NULL)) return -1;
    volatile uint32_t hpu_obj_len[64];
    for (size_t i = 0; i < 64; ++i) hpu_obj_len[i] = 0;
    for (size_t i = 0; i < span_count; ++i) {
        if (spans[i].line_count == 0 ||
            spans[i].line_offset >= HPU_MEM_LINE_COUNT ||
            spans[i].line_count > HPU_MEM_LINE_COUNT - spans[i].line_offset)
            return -2;
    }
)";
}

class DynamicWrapper {
public:
  explicit DynamicWrapper(raw_ostream &output) : out(output) {}

  void append(Instruction inst, uint32_t word, unsigned instruction,
              StringRef normalized);

private:
  void dma(Instruction inst, uint32_t word);
  void validateOperands(Instruction inst);

  raw_ostream &out;
  size_t dmaIndex = 0;
  int modulusSlot = -1;
};

std::string objectLength(unsigned object) {
  return "hpu_obj_len[" + std::to_string(object) + ']';
}

void DynamicWrapper::dma(Instruction inst, uint32_t word) {
  std::string object = objectLength(inst.dst);
  std::string span = "spans[" + std::to_string(dmaIndex++) + ']';
  if (inst.opcode == Opcode::Load) {
    unsigned mask = inst.mask ? inst.mask : (inst.modOrRel ? 0x20 : 0x1f);
    // The V1 memory ABI reserves four small-bank lines for the modulus table.
    const unsigned limit = inst.modOrRel ? 4 : ((mask & 0x1f) ? 1024 : 28);
    out << "    if (" << span << ".line_count > " << limit << ") return -3;\n"
        << "    " << object << " = " << span << ".line_count;\n";
    if (int(inst.dst) == modulusSlot)
      modulusSlot = -1;
    if (inst.modOrRel)
      modulusSlot = inst.dst;
  } else {
    out << "    if (" << object << " == 0 || " << span
        << ".line_count != " << object << ") return -5;\n";
  }
  out << "#if defined(__riscv)\n"
      << "    {\n"
      << "        register uintptr_t hpu_rs1 __asm__(\"x10\") = (uintptr_t)"
      << span << ".line_offset;\n"
      << "        register uintptr_t hpu_rs2 __asm__(\"x11\") = (uintptr_t)"
      << span << ".line_count;\n"
      << "        __asm__ volatile(\".word " << format_hex(word, 10, true)
      << "\" : : \"r\"(hpu_rs1), \"r\"(hpu_rs2) : \"memory\");\n"
      << "    }\n"
      << "#endif\n";
  if (inst.opcode == Opcode::Store && inst.modOrRel) {
    if (int(inst.dst) == modulusSlot)
      modulusSlot = -1;
    out << "    " << object << " = 0;\n";
  }
}

void DynamicWrapper::validateOperands(Instruction inst) {
  auto object = objectLength(inst.dst);
  auto rhs = objectLength(inst.rhs);
  switch (inst.opcode) {
  case Opcode::Add:
  case Opcode::Sub:
  case Opcode::Mul:
  case Opcode::Copy:
  case Opcode::MulOnline: {
    auto lhs = objectLength(inst.lhs);
    out << "    if (" << lhs << " == 0";
    if (inst.opcode == Opcode::MulOnline)
      out << " || " << lhs << " < 2 || " << lhs << " > 1024 || (" << lhs
          << " & (" << lhs << " - 1)) != 0 || " << rhs << " != 2";
    else if (inst.opcode != Opcode::Copy)
      out << " || " << lhs << " != " << rhs;
    out << ") return -6;\n"
        << "    " << object << " = " << lhs << ";\n";
    break;
  }
  case Opcode::Ntt:
  case Opcode::Intt:
    out << "    if (" << object << " < 2 || " << object << " > 1024 || ("
        << object << " & (" << object << " - 1)) != 0 || " << rhs
        << " != 2 || UINT32_C(" << (1u << inst.index) << ") >= " << object
        << " * 64) return -7;\n";
    break;
  case Opcode::ModLd:
    out << "    if (UINT32_C(" << (inst.index >> 4) << ") >= hpu_obj_len["
        << modulusSlot << "]) return -8;\n";
    break;
  case Opcode::Free:
    if (int(inst.dst) == modulusSlot)
      modulusSlot = -1;
    out << "    " << object << " = 0;\n";
    break;
  default:
    break;
  }
}

void DynamicWrapper::append(Instruction inst, uint32_t word, unsigned index,
                            StringRef normalized) {
  out << "    /* " << index << ": " << normalized << " */\n";
  if (inst.isDma()) {
    dma(inst, word);
    return;
  }
  validateOperands(inst);
  out << "#if defined(__riscv)\n"
      << "    __asm__ volatile(\".word " << format_hex(word, 10, true)
      << "\" : : : \"memory\");\n"
      << "#endif\n";
}

} // namespace

Error renderProgram(const Executable &exe, StringRef stem,
                    ArrayRef<std::optional<size_t>> dmaOperations,
                    const json::Array &operations, Files &files) {
  std::string prefix = "HPU_PROGRAM_" + stem.upper();
  std::string base = ("program/" + stem).str();
  raw_string_ostream header(files[base + ".h"]);
  raw_string_ostream source(files[base + ".c"]);
  raw_string_ostream asmOut(files[base + ".asm"]);
  raw_string_ostream inst32(files[base + ".inst32"]);
  raw_string_ostream cmd26(files[base + ".cmd26"]);
  raw_string_ostream csv(files["program/dma_relocation_manifest.csv"]);
  csv << "instruction_index,dma_index,operation_index,operation_id,"
         "operation_dma_index,direction,object_slot,type_or_release,flag,"
         "allocation_id,line_offset,line_count,word_hex,normalized_asm,cp\n";

  renderHeader(header, stem, prefix, exe.dma.size());
  beginDynamicWrapper(source, stem, prefix, exe.imageLines);
  DynamicWrapper dynamic(source);
  std::string fixedCommands;
  raw_string_ostream fixed(fixedCommands);
  std::vector<unsigned> operationDmaCounts(operations.size());
  unsigned dmaIndex = 0, applicationDmaCount = 0, previousLength = 0;
  for (auto [index, word] : llvm::enumerate(exe.instructions)) {
    auto inst = decode(word);
    if (!inst)
      return inst.takeError();
    auto normalized = assembly(*inst);
    asmOut << normalized << '\n';
    inst32 << std::bitset<32>(word).to_string() << '\n';
    uint32_t command = (word >> 7) | (uint32_t(inst->isDma()) << 25);
    cmd26 << std::bitset<26>(command).to_string() << '\n';
    dynamic.append(*inst, word, index, normalized);
    if (inst->isDma()) {
      const auto &span = exe.dma[dmaIndex];
      const auto &buffer = exe.buffers[span.buffer];
      csv << index << ',' << dmaIndex << ',';
      auto operation = dmaOperations[dmaIndex++];
      if (operation)
        csv << *operation << ",\""
            << *operations[*operation].getAsObject()->getString("id") << "\","
            << operationDmaCounts[*operation]++;
      else
        csv << ",\"$application\"," << applicationDmaCount++;
      csv << ',' << opcodeName(inst->opcode) << ',' << span.object << ','
          << span.modOrRel << ',' << span.mask << ",\"" << buffer.name << "\","
          << span.offset << ',' << span.lines << ','
          << format_hex(word, 10, true) << ",\"" << normalized << "\","
          << span.cp << '\n';
      fixed << "        \"li x10, " << span.offset << "\\n\\t\"\n";
      if (span.lines != previousLength) {
        fixed << "        \"li x11, " << span.lines << "\\n\\t\"\n";
        previousLength = span.lines;
      }
    }
    fixed << "        \".word " << format_hex(word, 10, true) << "\\n\\t\"\n";
  }

  source << "#if !defined(__riscv)\n    return -4;\n#else\n    return "
            "0;\n#endif\n}\n";
  if (!exe.dma.empty()) {
    source << "\nstatic const hpu_dma_span_t hpu_program_" << stem
           << "_resolved_spans[] = {\n";
    for (const auto &span : exe.dma)
      source << "    { UINT32_C(" << span.offset << "), UINT32_C(" << span.lines
             << ") },\n";
    source << "};\n";
  }
  source << "\n/* Fixed spans validated at generation; x11 changes only with "
            "DMA length. */\n"
         << "int hpu_run_" << stem << "(void) {\n";
  if (!exe.dma.empty())
    source << "    (void)hpu_program_" << stem << "_resolved_spans;\n";
  source << "#if defined(__riscv)\n"
         << "    __asm__ volatile(\n"
         << fixedCommands << "        : : : \"x10\", \"x11\", \"memory\");\n"
         << "    return 0;\n#else\n    return -4;\n#endif\n}\n";
  return Error::success();
}

} // namespace hpu::target::v1
