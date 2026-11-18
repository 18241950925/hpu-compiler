execute_process(
  COMMAND "${HPU_OPT}" --hpu-verify-program "${INPUT}" -o "${OUTPUT}"
  RESULT_VARIABLE status ERROR_VARIABLE diagnostics)
if(NOT status STREQUAL "0")
  message(FATAL_ERROR "Initial round trip failed (${status})\n${diagnostics}")
endif()

execute_process(
  COMMAND "${HPU_OPT}" --hpu-verify-program "${OUTPUT}"
  RESULT_VARIABLE status OUTPUT_VARIABLE reprinted ERROR_VARIABLE diagnostics)
if(NOT status STREQUAL "0")
  message(FATAL_ERROR "Printed IR failed to parse (${status})\n${diagnostics}")
endif()

file(READ "${OUTPUT}" printed)
if(NOT printed STREQUAL reprinted)
  message(FATAL_ERROR "Printing the reparsed IR changed its representation")
endif()
