# SPDX-License-Identifier: MIT
# Verifies every public C header in include/ compiles cleanly on its own under
# strict C11 (-std=c11) and C++17 (-std=c++17), and verifies usvk_catalog.h
# requires zero Vulkan headers.

if(NOT DEFINED INCLUDE_DIR)
    message(FATAL_ERROR "INCLUDE_DIR is required")
endif()
if(NOT DEFINED C_COMPILER AND NOT DEFINED CXX_COMPILER)
    message(FATAL_ERROR "At least one compiler is required")
endif()

file(GLOB PUBLIC_C_HEADERS "${INCLUDE_DIR}/usvk*.h")
if(NOT PUBLIC_C_HEADERS)
    message(FATAL_ERROR "No public usvk*.h headers found in ${INCLUDE_DIR}")
endif()

set(WORK_DIR "${CMAKE_CURRENT_BINARY_DIR}/header_check_tmp")
file(MAKE_DIRECTORY "${WORK_DIR}")

foreach(hdr ${PUBLIC_C_HEADERS})
    get_filename_component(name "${hdr}" NAME)
    string(REGEX REPLACE "[^A-Za-z0-9_]" "_" sym "${name}")
    set(skip_vulkan OFF)
    if(name STREQUAL "usvk_catalog.h")
        set(skip_vulkan ON)
    endif()

    if(C_COMPILER)
        set(src "${WORK_DIR}/check_${name}.c")
        set(obj "${WORK_DIR}/check_${name}.c.o")
        file(WRITE "${src}" "#include \"${name}\"\nint usvk_header_check_${sym}(void) { return 0; }\n")
        set(flags -std=c11 -c "${src}" -o "${obj}" -I "${INCLUDE_DIR}")
        if(VULKAN_INCLUDE_DIR AND NOT skip_vulkan)
            list(APPEND flags -I "${VULKAN_INCLUDE_DIR}")
        endif()
        if(NOT MSVC)
            list(APPEND flags -Wall -Wextra -Werror)
        endif()
        execute_process(
            COMMAND "${C_COMPILER}" ${flags}
            RESULT_VARIABLE rc
            OUTPUT_VARIABLE out
            ERROR_VARIABLE err
        )
        if(NOT rc EQUAL 0)
            message(FATAL_ERROR "C11 standalone header check failed for ${name}:\n${out}\n${err}")
        endif()
    endif()

    if(CXX_COMPILER)
        set(src "${WORK_DIR}/check_${name}.cpp")
        set(obj "${WORK_DIR}/check_${name}.cpp.o")
        file(WRITE "${src}" "#include \"${name}\"\nint usvk_header_check_${sym}() { return 0; }\n")
        set(flags -std=c++17 -c "${src}" -o "${obj}" -I "${INCLUDE_DIR}")
        if(VULKAN_INCLUDE_DIR AND NOT skip_vulkan)
            list(APPEND flags -I "${VULKAN_INCLUDE_DIR}")
        endif()
        if(NOT MSVC)
            list(APPEND flags -Wall -Wextra -Werror)
        endif()
        execute_process(
            COMMAND "${CXX_COMPILER}" ${flags}
            RESULT_VARIABLE rc
            OUTPUT_VARIABLE out
            ERROR_VARIABLE err
        )
        if(NOT rc EQUAL 0)
            message(FATAL_ERROR "C++17 standalone header check failed for ${name}:\n${out}\n${err}")
        endif()
    endif()
endforeach()
