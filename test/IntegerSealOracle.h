#ifndef HPU_TEST_INTEGER_SEAL_ORACLE_H
#define HPU_TEST_INTEGER_SEAL_ORACLE_H

#include "hpu/Target/Kernel.h"

namespace hpu::test {

void checkIntegerModSwitch(const target::CompiledKernel &kernel,
                           const char *referenceDirectory = nullptr);

} // namespace hpu::test

#endif
