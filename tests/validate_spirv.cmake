# Copyright (c) 2026 Q2RTX FSR Vulkan contributors
# SPDX-License-Identifier: MIT

file(GLOB modules "${FOLDER}/*.spv")
list(LENGTH modules count)
if(NOT count EQUAL EXPECTED_COUNT)
    message(FATAL_ERROR "expected ${EXPECTED_COUNT} SPIR-V modules, found ${count}")
endif()
foreach(module IN LISTS modules)
    execute_process(COMMAND "${VALIDATOR}" --target-env vulkan1.2 "${module}"
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "SPIR-V validation failed for ${module}:\n${output}${error}")
    endif()
endforeach()
