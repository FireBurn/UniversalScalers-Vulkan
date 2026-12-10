# SPDX-License-Identifier: MIT
# Verifies key scripts, docs, and public v2.0.0 headers exist.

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
    "tools/extract_fsr412_vk.py"
    "tools/dlssnr/extract_model.sh"
    "tools/dlssnr/compile_dlssnr_shaders.py"
    "include/usvk.h"
    "include/usvk_catalog.h"
    "include/usvk_types.h"
    "include/usvk_capabilities.h"
    "include/usvk_fsr4.h"
    "include/usvk_upscaler.h"
    "include/usvk_framegen.h"
    "include/usvk_neural_render.h"
)

foreach(rel ${REQUIRED_FILES})
    if(NOT EXISTS "${MODULE_DIR}/${rel}")
        message(FATAL_ERROR "Documented standalone file missing from module tree: ${rel}")
    endif()
endforeach()
