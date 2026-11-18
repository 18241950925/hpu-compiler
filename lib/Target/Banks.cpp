#include "Banks.h"

#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>

using namespace llvm;

namespace hpu::target {

namespace {
constexpr unsigned granule = 128;
constexpr unsigned ordinaryCapacity = 1024;
constexpr unsigned smallCapacity = 32;
constexpr unsigned ordinaryMask = 0x1f;
constexpr unsigned smallMask = 0x20;
} // namespace

Banks::Banks(unsigned reserved) : reserved(reserved) { account(); }

const Placement *Banks::lookup(unsigned object) const {
  return objects[object] ? &*objects[object] : nullptr;
}

std::optional<Placement> Banks::find(unsigned lines, unsigned mask,
                                     unsigned preference, ReadCosts costs,
                                     unsigned replace,
                                     bool modulusTable) const {
  auto fits = [&](unsigned bank, unsigned base, unsigned capacity) {
    for (unsigned id = 0; id < objectCount; ++id)
      if (const auto *slot = lookup(id);
          id != replace && slot && slot->bank == bank &&
          base < slot->base + slot->capacity && slot->base < base + capacity)
        return false;
    return true;
  };
  if (modulusTable)
    return (mask & smallMask) && lines <= reserved && fits(5, 0, reserved)
               ? std::optional(Placement{5, 0, lines, reserved, true})
               : std::nullopt;
  if (mask & smallMask)
    for (unsigned base = alignTo(reserved, 2); base + lines <= smallCapacity;
         base += 2)
      if (fits(5, base, lines))
        return Placement{5, base, lines, lines, false};

  unsigned capacity = std::max<uint64_t>(granule, PowerOf2Ceil(lines));
  std::optional<Placement> best;
  for (unsigned k = 0; k < regularBanks; ++k) {
    unsigned bank = (preference + k) % regularBanks;
    if (!(mask & (1u << bank)) || (best && costs[bank] >= costs[best->bank]))
      continue;
    for (unsigned base = 0; base + capacity <= ordinaryCapacity;
         base += capacity)
      if (fits(bank, base, capacity)) {
        best = Placement{bank, base, lines, capacity, false};
        break;
      }
  }
  return best;
}

Error Banks::unavailable(Instruction inst, unsigned lines,
                         unsigned mask) const {
  std::string message;
  raw_string_ostream out(message);
  out << opcodeName(inst.opcode) << " p" << inst.dst;
  if (inst.opcode == Opcode::Ntt || inst.opcode == Opcode::Intt)
    out << " stage " << inst.index << ", input bank " << lookup(inst.dst)->bank;
  out << ": no allowed bank interval for " << lines << " actual lines ("
      << std::max<uint64_t>(granule, PowerOf2Ceil(lines))
      << " reserved in an ordinary bank), mask " << mask << ". Occupied:";
  for (unsigned id = 0; id < objectCount; ++id)
    if (const auto *slot = lookup(id))
      out << " p" << id << "=bank" << slot->bank << '[' << slot->base << ','
          << slot->base + slot->capacity << ')';
  return createStringError(message);
}

void Banks::account(const Placement *inFlight) {
  unsigned regular = 0, small = reserved, live = 0;
  auto count = [&](const Placement &slot) {
    if (slot.bank < regularBanks)
      regular += slot.capacity;
    else if (!slot.modulusTable)
      small += slot.capacity;
  };
  for (const auto &slot : objects)
    if (slot) {
      ++live;
      count(*slot);
    }
  if (inFlight)
    count(*inFlight);
  report.peakObjects = std::max(report.peakObjects, live);
  report.peakRegularLines = std::max(report.peakRegularLines, regular);
  report.peakSmallLines = std::max(report.peakSmallLines, small);
}

Error Banks::apply(Instruction inst, unsigned dmaLines) {
  const Placement *dst = lookup(inst.dst);
  if (inst.opcode == Opcode::ModLd || inst.opcode == Opcode::Sync)
    return Error::success();
  if (inst.opcode == Opcode::Free || inst.opcode == Opcode::Store) {
    if (!dst)
      return createStringError("p%u is not resident", inst.dst);
    if (inst.opcode == Opcode::Store &&
        (dst->modulusTable || dst->lines != dmaLines))
      return createStringError(
          "DSTORE length or object kind does not match p%u", inst.dst);
    if (inst.opcode == Opcode::Free || inst.modOrRel)
      objects[inst.dst].reset();
    return Error::success();
  }

  unsigned mask = ordinaryMask, preference = inst.dst % regularBanks;
  unsigned lines = dmaLines, replace = inst.dst;
  bool modulusTable = false, transform = false;
  ReadCosts costs{};
  if (inst.opcode == Opcode::Load) {
    if (lines < 1 || lines > ordinaryCapacity)
      return createStringError("DLOAD length must be in [1, 1024]");
    modulusTable = inst.modOrRel;
    mask = inst.mask ? inst.mask : modulusTable ? smallMask : ordinaryMask;
    if (modulusTable && (mask != smallMask || lines > reserved))
      return createStringError(
          "modulus table exceeds its reserved Bank 5 region");
  } else {
    transform = inst.opcode == Opcode::Ntt || inst.opcode == Opcode::Intt;
    bool parameters = transform || inst.opcode == Opcode::MulOnline;
    const Placement *lhs = transform ? dst : lookup(inst.lhs);
    const Placement *rhs =
        inst.opcode == Opcode::Copy ? nullptr : lookup(inst.rhs);
    if (!lhs || lhs->modulusTable || (inst.opcode != Opcode::Copy && !rhs) ||
        (rhs && rhs->modulusTable))
      return createStringError("%s requires resident data objects",
                               opcodeName(inst.opcode).data());
    lines = lhs->lines;
    if (parameters && (rhs->lines != 2 || lines < 2 || !isPowerOf2_32(lines)))
      return createStringError("transform/online PMUL needs two parameter "
                               "lines and power-of-two data");
    if (!parameters && rhs && rhs->lines != lines)
      return createStringError("pointwise data lengths differ");
    if (transform) {
      // The source interval stays live until the transform has completed.
      replace = objectCount;
      if (lhs->bank < regularBanks) {
        mask &= ~(1u << lhs->bank);
        preference = (lhs->bank + 1) % regularBanks;
      } else {
        preference = 0;
      }
    } else {
      if (dst && dst->modulusTable)
        return createStringError(
            "arithmetic cannot overwrite the modulus table");
      if (dst && dst->lines == lines)
        return Error::success();
      if (lhs->bank < regularBanks)
        ++costs[lhs->bank];
      if (!parameters && rhs && rhs->bank < regularBanks)
        ++costs[rhs->bank];
    }
  }
  auto next = find(lines, mask, preference, costs, replace, modulusTable);
  if (!next)
    return unavailable(inst, lines, mask);
  if (transform)
    account(&*next);
  objects[inst.dst] = next;
  account();
  return Error::success();
}

} // namespace hpu::target
