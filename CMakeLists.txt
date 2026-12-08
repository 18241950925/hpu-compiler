cmake_minimum_required(VERSION 3.20)
project(hpu-compiler LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(MLIR REQUIRED CONFIG)
message(STATUS "Using MLIR from ${MLIR_DIR} (LLVM ${LLVM_PACKAGE_VERSION})")
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories("${PROJECT_SOURCE_DIR}/include" "${PROJECT_BINARY_DIR}/include")
add_definitions(${LLVM_DEFINITIONS})

add_subdirectory(include/hpu/Dialect/Fhe)
add_subdirectory(include/hpu/Dialect/Poly)
add_subdirectory(include/hpu/Dialect/Target)

add_mlir_library(HPUIR
  lib/IR/RingMath.cpp
  lib/Dialect/Fhe/Fhe.cpp
  lib/Dialect/Poly/Poly.cpp
  lib/Dialect/Target/Target.cpp
  lib/IR/FheLowering.cpp
  lib/IR/Interpret.cpp
  lib/IR/VerifyProgram.cpp
  lib/Target/Allocate.cpp
  lib/Target/Banks.cpp
  lib/Target/Encode.cpp
  lib/Target/Execute.cpp
  lib/Target/Instruction.cpp
  lib/Target/Ntt.cpp
  lib/Target/Passes.cpp
  lib/Target/Select.cpp
  lib/Target/TargetConfig.cpp
  lib/Target/V1Package.cpp
  lib/Target/V1Program.cpp
  lib/Target/V1Reference.cpp
  lib/Target/V1Verify.cpp

  DEPENDS
  MLIRFheOpsIncGen
  MLIRPolyOpsIncGen
  MLIRTargetOpsIncGen

  LINK_LIBS PUBLIC
  MLIRFuncDialect
  MLIRInferTypeOpInterface
  MLIRIR
  MLIRPass
  MLIRSideEffectInterfaces
  MLIRTransformUtils
)
target_include_directories(HPUIR PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
)
target_include_directories(HPUIR SYSTEM PUBLIC
  "$<BUILD_INTERFACE:${LLVM_INCLUDE_DIRS};${MLIR_INCLUDE_DIRS}>"
)

set(HPU_COMPILER_REVISION unknown)
set(HPU_COMPILER_WORKTREE unknown)
find_package(Git QUIET)
if(Git_FOUND)
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    OUTPUT_VARIABLE hpu_revision
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
    RESULT_VARIABLE hpu_git_result
  )
  if(hpu_git_result EQUAL 0)
    set(HPU_COMPILER_REVISION "${hpu_revision}")
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" status --porcelain
      WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
      OUTPUT_VARIABLE hpu_git_status
      ERROR_QUIET
      RESULT_VARIABLE hpu_git_result
    )
    if(hpu_git_result EQUAL 0)
      if(hpu_git_status)
        set(HPU_COMPILER_WORKTREE dirty-at-configure)
      else()
        set(HPU_COMPILER_WORKTREE clean-at-configure)
      endif()
    endif()
  endif()
endif()
set_property(SOURCE lib/Target/V1Package.cpp PROPERTY COMPILE_DEFINITIONS
  HPU_COMPILER_REVISION="${HPU_COMPILER_REVISION}"
  HPU_COMPILER_WORKTREE="${HPU_COMPILER_WORKTREE}"
  HPU_COMPILER_CXX="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
)

add_executable(hpu-opt tools/hpu-opt.cpp)
llvm_update_compile_flags(hpu-opt)
target_link_libraries(hpu-opt PRIVATE HPUIR MLIROptLib)

add_executable(hpu-compile tools/hpu-compile.cpp)
llvm_update_compile_flags(hpu-compile)
target_link_libraries(hpu-compile PRIVATE HPUIR MLIRParser)

include(CTest)
if(BUILD_TESTING)
  add_subdirectory(test)
endif()
