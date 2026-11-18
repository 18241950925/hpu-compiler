function(check)
  execute_process(COMMAND ${ARGV} RESULT_VARIABLE status
    OUTPUT_VARIABLE output ERROR_VARIABLE diagnostics)
  if(NOT status STREQUAL "0")
    message(FATAL_ERROR "Command ${ARGV} failed (${status})\n${output}\n${diagnostics}")
  endif()
endfunction()

file(MAKE_DIRECTORY "${OUTPUT}")
check("${HPU_OPT}" "${INPUT}" "--hpu-select=target-file=${TARGET}"
  --mlir-print-debuginfo -o "${OUTPUT}/select.mlir")
check("${HPU_OPT}" "${OUTPUT}/select.mlir" --hpu-allocate
  --mlir-print-debuginfo -o "${OUTPUT}/allocate.mlir")
check("${HPU_OPT}" "${OUTPUT}/allocate.mlir" --hpu-replay
  --mlir-print-debuginfo -o "${OUTPUT}/replayed.mlir")
check("${CMAKE_COMMAND}" -E compare_files "${OUTPUT}/allocate.mlir" "${OUTPUT}/replayed.mlir")

# The CLI requires a fresh destination, so replace only this test's output.
set(package "${OUTPUT}/compile")
file(REMOVE_RECURSE "${package}")
check("${HPU_COMPILE}" "${INPUT}" --target "${TARGET}" --emit-ir -o "${package}")
check("${HPU_OPT}" "${package}/allocated.mlir" --hpu-replay -o "${OUTPUT}/checked.mlir")
file(SIZE "${package}/program.inst32" bytes)
if(NOT bytes EQUAL 140)
  message(FATAL_ERROR "Expected 35 instructions in the streaming NTT, got ${bytes} bytes")
endif()
