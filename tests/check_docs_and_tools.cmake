# SPDX-License-Identifier: MIT
# Verifies key scripts, docs, and public headers exist.

if(NOT DEFINED MODULE_DIR)
    message(FATAL_ERROR "MODULE_DIR is required")
endif()

set(REQUIRED_FILES
    "README.md"
    "INTEGRATION_GUIDE.md"
    "UPSTREAM.md"
    "NOTICE.md"
    "CMakeLists.txt"
    "tools/capability_probe.c"
    "tools/usvk_setup.cpp"
    "src/setup/fetch.cpp"
    "upstream/dxil-spirv/LICENSES.txt"
    "include/usvk.h"
    "include/usvk_catalog.h"
    "include/usvk_types.h"
    "include/usvk_capabilities.h"
    "include/usvk_fsr4.h"
    "include/usvk_upscaler.h"
    "include/usvk_framegen.h"
    "include/usvk_neural_render.h"
    "include/usvk_setup.h"
    "upstream/zstd-1.6.0/LICENSE"
    "upstream/glslang-16.7.0/LICENSE.txt"
)

foreach(rel ${REQUIRED_FILES})
    if(NOT EXISTS "${MODULE_DIR}/${rel}")
        message(FATAL_ERROR "Documented standalone file missing from module tree: ${rel}")
    endif()
endforeach()
