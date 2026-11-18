file(REMOVE_RECURSE "${OUTPUT}")
file(MAKE_DIRECTORY "${OUTPUT}")
set(inputs "${OUTPUT}/inputs")
set(manifest "${inputs}/reference.json")
set(response "${inputs}/inputs.rsp")
execute_process(COMMAND "${HPU_SEAL_TEST}" "${INPUT}" "${inputs}"
  RESULT_VARIABLE status OUTPUT_VARIABLE log ERROR_VARIABLE error)
if(NOT status EQUAL 0)
  message(FATAL_ERROR "Failed to generate modified-SEAL reference\n${log}${error}")
endif()

function(compile_package source reference response_file destination validator expected_error)
  execute_process(COMMAND "${HPU_COMPILE}" "${source}" --target "${TARGET}"
      --package-v1 --reference "${reference}" "@${response_file}"
      --validator "${validator}" -o "${destination}"
      RESULT_VARIABLE status OUTPUT_VARIABLE log ERROR_VARIABLE error)
  file(GLOB staging "${destination}.staging-*")
  if(staging)
    message(FATAL_ERROR "Leaked package staging directory ${staging}")
  endif()
  if(expected_error)
    if(status EQUAL 0 OR NOT error MATCHES "${expected_error}")
      message(FATAL_ERROR "Expected ${expected_error}\n${log}${error}")
    endif()
  elseif(NOT status EQUAL 0)
    message(FATAL_ERROR "V1 compile failed\n${log}${error}")
  endif()
endfunction()

set(package "${OUTPUT}/terminal")
compile_package("${INPUT}" "${manifest}" "${response}" "${package}" "${VALIDATOR}" "")
execute_process(COMMAND "${VALIDATOR}" "${package}" RESULT_VARIABLE status)
if(NOT status EQUAL 0)
  message(FATAL_ERROR "Published V1 package failed validation")
endif()

file(READ "${package}/metadata/operation_graph.json" graph)
file(READ "${package}/oracle/report.json" report)
file(STRINGS "${package}/golden/golden_manifest.csv" golden)
list(LENGTH golden count)
string(JSON final_id GET "${graph}" operations 2 id)
string(JSON node_words GET "${report}" compared_node_words)
string(JSON output_words GET "${report}" host_instruction_model compared_words)
string(JSON hardware GET "${report}" hardware_verified)
if(NOT count EQUAL 7 OR NOT final_id STREQUAL "node_2" OR
    NOT node_words EQUAL 212992 OR NOT output_words EQUAL 49152 OR hardware)
  message(FATAL_ERROR "Unexpected V1 graph, golden coverage or oracle report")
endif()

file(READ "${package}/program/dma_relocation_manifest.csv" dma)
if(NOT dma MATCHES "0,0,,\"[$]application\",0,dload" OR
    NOT dma MATCHES ",2,\"node_2\",[0-9]+,dstore")
  message(FATAL_ERROR "DMA ownership differs from the scheme graph")
endif()

file(SHA256 "${package}/provenance/files.csv" before)
compile_package("${INPUT}" "${manifest}" "${response}" "${package}" "${VALIDATOR}" "File exists")
file(SHA256 "${package}/provenance/files.csv" after)
if(NOT before STREQUAL after)
  message(FATAL_ERROR "Existing package was modified")
endif()

# Keep the coefficient lengths valid while changing a reference limb and a
# bound input. This exercises the two independent checks.
file(READ "${manifest}" original_reference)
string(REPLACE "\"node_0_c0.u32.bin\"" "\"node_0_c1.u32.bin\""
  bad_reference "${original_reference}")
file(WRITE "${inputs}/bad-reference.json" "${bad_reference}")
set(rejected "${OUTPUT}/rejected")
compile_package("${INPUT}" "${inputs}/bad-reference.json" "${response}"
  "${rejected}" "${VALIDATOR}" "CKKS oracle node 0 component 0 limb 0")
file(READ "${response}" original_arguments)
string(REPLACE "/input_0.u32.bin" "/input_4.u32.bin" wrong_arguments "${original_arguments}")
file(WRITE "${inputs}/bad-inputs.rsp" "${wrong_arguments}")
compile_package("${INPUT}" "${manifest}" "${inputs}/bad-inputs.rsp"
  "${rejected}" "${VALIDATOR}" "input SHA-256 differs")
find_program(reject_validator false REQUIRED)
compile_package("${INPUT}" "${manifest}" "${response}" "${rejected}"
  "${reject_validator}" "V1 validator exited with status")
if(EXISTS "${rejected}")
  message(FATAL_ERROR "A rejected package was published")
endif()

# A repeated export of the intermediate value shares a single physical golden.
file(READ "${INPUT}" mlir)
string(REPLACE "-> (!out {hpufhe.export_name = \"result\"})"
  "-> (!relin {hpufhe.export_name = \"intermediate\"}, !relin {hpufhe.export_name = \"alias\"}, !input {hpufhe.export_name = \"forwarded\"}, !out {hpufhe.export_name = \"result\"})"
  mlir "${mlir}")
string(REPLACE "return %z : !out" "return %r, %r, %x, %z : !relin, !relin, !input, !out"
  mlir "${mlir}")
set(exports_source "${OUTPUT}/exports.mlir")
set(exports_package "${OUTPUT}/exports")
file(WRITE "${exports_source}" "${mlir}")
compile_package("${exports_source}" "${manifest}" "${response}"
  "${exports_package}" "${VALIDATOR}" "")
file(READ "${exports_package}/metadata/operation_graph.json" graph)
file(STRINGS "${exports_package}/golden/golden_manifest.csv" golden)
list(LENGTH golden count)
string(JSON marked LENGTH "${graph}" marked_outputs)
string(JSON intermediate GET "${graph}" marked_outputs 0 golden_object_id)
string(JSON alias GET "${graph}" marked_outputs 1 golden_object_id)
string(JSON forwarded GET "${graph}" operations 3 kind)
if(NOT count EQUAL 23 OR NOT marked EQUAL 4 OR NOT intermediate STREQUAL "step_1" OR
    NOT alias STREQUAL intermediate OR NOT forwarded STREQUAL "forward")
  message(FATAL_ERROR "Unexpected V1 output ownership or golden coverage")
endif()
