function(add_ir_roundtrip name input)
  add_test(NAME ${name}
    COMMAND "${CMAKE_COMMAND}"
      -DHPU_OPT=$<TARGET_FILE:hpu-opt>
      "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/${input}"
      "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/${name}.mlir"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/RoundTrip.cmake")
endfunction()

add_ir_roundtrip(hpufhe-ckks-chain fhe/ckks-chain.mlir)
add_ir_roundtrip(hpupoly-ntt poly/ntt.mlir)
add_ir_roundtrip(hpupoly-operations poly/operations.mlir)

add_test(NAME hpufhe-integer-schemes
  COMMAND hpu-opt --hpu-verify-program --split-input-file
    "${CMAKE_CURRENT_SOURCE_DIR}/fhe/integer-schemes.mlir")

foreach(stage IN ITEMS fhe poly program)
  add_test(NAME hpu-invalid-${stage}
    COMMAND hpu-opt --hpu-verify-program --split-input-file --verify-diagnostics
      "${CMAKE_CURRENT_SOURCE_DIR}/invalid-${stage}.mlir")
endforeach()

add_executable(hpu-builder-test BuilderTest.cpp)
llvm_update_compile_flags(hpu-builder-test)
target_link_libraries(hpu-builder-test PRIVATE HPUIR)
add_test(NAME hpu-builder COMMAND hpu-builder-test)

add_executable(hpu-target-test TargetTest.cpp)
llvm_update_compile_flags(hpu-target-test)
target_link_libraries(hpu-target-test PRIVATE HPUIR MLIRParser)
add_test(NAME hpu-target-kernels
  COMMAND hpu-target-test
    "${CMAKE_CURRENT_SOURCE_DIR}/poly/ntt.mlir"
    "${CMAKE_CURRENT_SOURCE_DIR}/target/ntt-pipelines.mlir")

add_test(NAME hpu-target-stages
  COMMAND "${CMAKE_COMMAND}"
    -DHPU_OPT=$<TARGET_FILE:hpu-opt>
    -DHPU_COMPILE=$<TARGET_FILE:hpu-compile>
    "-DTARGET=${CMAKE_CURRENT_SOURCE_DIR}/target/abi4.json"
    "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/poly/ntt.mlir"
    "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/target-stages"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/TargetStages.cmake")

add_executable(hpu-ckks-test CkksTest.cpp)
llvm_update_compile_flags(hpu-ckks-test)
target_link_libraries(hpu-ckks-test PRIVATE HPUIR MLIRParser)
add_test(NAME hpu-ckks-lowering
  COMMAND hpu-ckks-test
    "${CMAKE_CURRENT_SOURCE_DIR}/fhe/ckks-chain.mlir"
    "${CMAKE_CURRENT_SOURCE_DIR}/fhe/ckks-levels.mlir")

add_executable(hpu-bfv-mod-switch-test BfvModSwitchTest.cpp)
target_link_libraries(hpu-bfv-mod-switch-test PRIVATE HPUIR MLIRParser)
add_test(NAME hpu-bfv-mod-switch
  COMMAND hpu-bfv-mod-switch-test
    "${CMAKE_CURRENT_SOURCE_DIR}/fhe/bfv-mod-switch.mlir")
add_test(NAME hpu-bgv-mod-switch
  COMMAND hpu-target-test --bgv
    "${CMAKE_CURRENT_SOURCE_DIR}/fhe/bgv-mod-switch.mlir")

set(HPU_MODIFIED_SEAL_DIR "" CACHE PATH
  "Directory with the pinned modified-SEAL SEALConfig.cmake for differential tests")
set(HPU_V1_VALIDATOR "" CACHE FILEPATH
  "Path to the inline-asm hpu_validate_package binary for V1 acceptance tests")
if(HPU_MODIFIED_SEAL_DIR)
  set(SEAL_DIR "${HPU_MODIFIED_SEAL_DIR}")
  find_package(SEAL CONFIG REQUIRED)
  add_executable(hpu-ckks-seal-test CkksSealTest.cpp)
  target_link_libraries(hpu-ckks-seal-test PRIVATE HPUIR MLIRParser SEAL::seal)
  add_test(NAME hpu-ckks-modified-seal
    COMMAND hpu-ckks-seal-test "${CMAKE_CURRENT_SOURCE_DIR}/fhe/ckks-chain.mlir")
  add_library(hpu-integer-seal-oracle STATIC IntegerSealOracle.cpp)
  target_link_libraries(hpu-integer-seal-oracle PRIVATE HPUIR SEAL::seal)
  target_compile_definitions(hpu-bfv-mod-switch-test PRIVATE HPU_TEST_MODIFIED_SEAL)
  target_link_libraries(hpu-bfv-mod-switch-test PRIVATE hpu-integer-seal-oracle)
  add_test(NAME hpu-bfv-modified-seal
    COMMAND hpu-bfv-mod-switch-test
      "${CMAKE_CURRENT_SOURCE_DIR}/fhe/bfv-mod-switch.mlir" --seal)
  add_executable(hpu-bgv-seal-test BgvSealTest.cpp)
  target_link_libraries(hpu-bgv-seal-test PRIVATE HPUIR MLIRParser hpu-integer-seal-oracle)
  add_test(NAME hpu-bgv-modified-seal
    COMMAND hpu-bgv-seal-test "${CMAKE_CURRENT_SOURCE_DIR}/fhe/bgv-mod-switch.mlir")

  foreach(case IN ITEMS ckks-chain-n128 ckks-chain-level3)
    add_test(NAME hpu-st-${case}
      COMMAND hpu-ckks-seal-test "${CMAKE_CURRENT_SOURCE_DIR}/fhe/${case}.mlir")
    set_tests_properties(hpu-st-${case} PROPERTIES LABELS st-candidate)
  endforeach()
  foreach(case IN ITEMS bfv-mod-switch-n8192 bfv-mod-switch-product)
    add_test(NAME hpu-st-${case}
      COMMAND hpu-bfv-mod-switch-test "${CMAKE_CURRENT_SOURCE_DIR}/fhe/${case}.mlir" --seal)
    set_tests_properties(hpu-st-${case} PROPERTIES LABELS st-candidate)
  endforeach()
  foreach(case IN ITEMS bgv-mod-switch-n8192 bgv-mod-switch-top)
    add_test(NAME hpu-st-${case}
      COMMAND hpu-bgv-seal-test "${CMAKE_CURRENT_SOURCE_DIR}/fhe/${case}.mlir")
    set_tests_properties(hpu-st-${case} PROPERTIES LABELS st-candidate)
  endforeach()

  if(HPU_V1_VALIDATOR)
    add_test(NAME hpu-ckks-package-v1
      COMMAND "${CMAKE_COMMAND}"
        -DHPU_COMPILE=$<TARGET_FILE:hpu-compile>
        -DHPU_SEAL_TEST=$<TARGET_FILE:hpu-ckks-seal-test>
        "-DVALIDATOR=${HPU_V1_VALIDATOR}"
        "-DTARGET=${CMAKE_CURRENT_SOURCE_DIR}/target/abi4.json"
        "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/fhe/ckks-chain.mlir"
        "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/ckks-package-v1"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/PackageV1.cmake")
  endif()
endif()
