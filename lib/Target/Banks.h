#ifndef HPU_TARGET_BANKS_H
#define HPU_TARGET_BANKS_H

#include "Instruction.h"
#include "hpu/Target/Kernel.h"

#include <array>

namespace hpu::target {

inline constexpr unsigned objectCount = 64;
inline constexpr unsigned regularBanks = 5;

struct Placement {
  unsigned bank;
  unsigned base;
  unsigned lines;
  unsigned capacity;
  bool modulusTable;
};

/// Hardware allocation rules at completion boundaries. Failed requests leave
/// the state unchanged, and transforms account for both intervals in flight.
class Banks {
public:
  explicit Banks(unsigned reserved);

  const Placement *lookup(unsigned object) const;
  llvm::Error apply(Instruction inst, unsigned dmaLines = 0);
  const ResourceReport &peaks() const { return report; }

private:
  using ReadCosts = std::array<unsigned, regularBanks>;

  std::optional<Placement> find(unsigned lines, unsigned mask,
                                unsigned preference, ReadCosts costs,
                                unsigned replace, bool modulusTable) const;
  llvm::Error unavailable(Instruction inst, unsigned lines,
                          unsigned mask) const;
  void account(const Placement *inFlight = nullptr);

  unsigned reserved;
  std::array<std::optional<Placement>, objectCount> objects;
  ResourceReport report;
};

} // namespace hpu::target

#endif
