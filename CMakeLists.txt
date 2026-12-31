cmake_minimum_required(VERSION 3.20)
# The version is that of the header, which newer libraries that replace this one are compared with.
file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/include/usvk_catalog.h" USVK_VERSION REGEX "#define USVK_API_VERSION_")
string(REGEX REPLACE "[^0-9;]" "" USVK_VERSION "${USVK_VERSION}")
string(REPLACE ";" "." USVK_VERSION "${USVK_VERSION}")
project(UniversalScalers_Vulkan VERSION ${USVK_VERSION} LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CMakeDependentOption)

option(USVK_BUILD_TESTS "Build UniversalScalers-Vulkan unit and GPU verification tests" ON)
option(USVK_BUILD_PROBE "Build usvk_capability_probe tool" ON)
option(USVK_BUILD_EXAMPLES "Build minimal consumer examples" OFF)
option(USVK_BUILD_SETUP "Let the library download and convert the files FSR 4, XeSS and DLSS need, and build usvk-setup, which does it by hand" ON)
option(USVK_NO_LOADER "Do not refer to the Vulkan loader: the program gives getInstanceProcAddr and getDeviceProcAddr" OFF)
# It has to work for programs that give no functions, so it needs the loader.
cmake_dependent_option(USVK_BUILD_SHARED "Build the shared library that can replace the one inside a game"
    ${PROJECT_IS_TOP_LEVEL} "NOT USVK_NO_LOADER" OFF)
option(USVK_INSTALL "Install UniversalScalers::Catalog and UniversalScalers::Vulkan targets" OFF)
option(USVK_BUILD_DLSS_NR "Compile card-agnostic DLSS 5 Neural Rendering shaders and runtime" ON)

if(NOT USVK_NO_LOADER)
    find_package(Vulkan REQUIRED)
    set(USVK_VULKAN Vulkan::Vulkan)
else()
    # The program may have a target for the headers already.
    if(NOT TARGET Vulkan::Headers)
        find_package(Vulkan)
    endif()
    if(NOT TARGET Vulkan::Headers)
        message(FATAL_ERROR "USVK_NO_LOADER still needs the Vulkan headers")
    endif()
    set(USVK_VULKAN Vulkan::Headers)
    if((USVK_BUILD_TESTS OR USVK_BUILD_PROBE OR USVK_BUILD_EXAMPLES) AND NOT TARGET Vulkan::Vulkan)
        find_package(Vulkan REQUIRED)
    endif()
endif()

# ----------------------------------------------------------------------------
# Target 1: UniversalScalers::Catalog (Pure C11, ZERO Vulkan dependency)
# ----------------------------------------------------------------------------
add_library(usvk_catalog STATIC src/usvk_catalog.c)
add_library(UniversalScalers::Catalog ALIAS usvk_catalog)
set_target_properties(usvk_catalog PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED YES
    C_EXTENSIONS OFF
    EXPORT_NAME Catalog
)
target_include_directories(usvk_catalog PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(usvk_catalog PRIVATE $<$<PLATFORM_ID:Linux>:m>)
if(NOT MSVC)
    target_compile_options(usvk_catalog PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ----------------------------------------------------------------------------
# Target 2: UniversalScalers::Vulkan (Unified Vulkan Upscalers + FrameGen + NR)
# ----------------------------------------------------------------------------
set(FFX_2_3_0_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/upstream/ffx-2.3.0/Kits/FidelityFX")

set(USVK_SDK2_SOURCES
    "${FFX_2_3_0_ROOT}/api/internal/ffx_assert.cpp"
    "${FFX_2_3_0_ROOT}/api/internal/ffx_message.cpp"
    "${FFX_2_3_0_ROOT}/api/internal/ffx_object_management.cpp"
    "${FFX_2_3_0_ROOT}/upscalers/fsr3/internal/ffx_fsr3upscaler.cpp"
    "${FFX_2_3_0_ROOT}/framegeneration/fsr3/internal/ffx_frameinterpolation.cpp"
    "${FFX_2_3_0_ROOT}/framegeneration/fsr3/internal/ffx_opticalflow.cpp"
    src/usvk_fsr3_bridge.cpp
    src/usvk_fsr3_upscaler.cpp
    src/usvk_framegen.cpp
    src/usvk_framegen_shaderblobs.cpp
)

set(USVK_CORE_SOURCES
    src/usvk_catalog.c
    src/usvk_dynapi.cpp
    src/usvk_dynapi_catalog.cpp
    src/usvk_setup.cpp
    src/usvk_store.cpp
    src/usvk_types.c
    src/usvk_vk.cpp
    src/usvk_capabilities.c
    src/usvk_fsr4.c
    src/usvk_fsr4_assets.c
    src/usvk_fsr4_provider.c
    src/usvk_fsr4_schedule.c
    src/usvk_upscaler.c
    src/usvk_mlfg.c
    src/usvk_mlfg_schedule.c
    src/usvk_framegen_policy.c
    src/usvk_framegen_presenter.cpp
    src/usvk_fsr3_bundle.c
    src/usvk_fsr3_catalog.c
    src/usvk_fsr3_descriptor.c
    src/usvk_fsr3_pipeline.c
    src/usvk_fsr3_reflection.c
    src/usvk_dlss.c
    src/usvk_dlss4.cpp
    src/usvk_dlss45.cpp
    src/usvk_dlss45_weights.cpp
    src/usvk_native.cpp
    src/usvk_spatial.cpp
    src/usvk_asr.cpp
    src/usvk_dlssg.cpp
    src/usvk_xefg.cpp
    src/usvk_dlss4_weights.cpp
    src/usvk_xess.c
    src/usvk_xess_recovered.cpp
    src/usvk_sgsr2.c
    src/usvk_nis.c
    ${USVK_SDK2_SOURCES}
)
if(NOT USVK_NO_LOADER)
    list(APPEND USVK_CORE_SOURCES src/usvk_vk_loader.c)
endif()

if(USVK_BUILD_DLSS_NR)
    set(USVK_GLSLANG "glslangValidator" CACHE STRING "GLSL compiler for the DLSS 5 shaders: a program or generator expression")
    # A game can have them made where it ships them: beside usvk-setup, where the library looks.
    if(NOT USVK_DLSS_NR_SHADER_OUTPUT_DIR)
        set(USVK_DLSS_NR_SHADER_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/dlssnr_shaders")
    endif()
    include(cmake/dlssnr_shaders.cmake)
    usvk_add_dlssnr_shaders(usvk_dlssnr_shaders "${USVK_GLSLANG}" "${USVK_DLSS_NR_SHADER_OUTPUT_DIR}")
    list(APPEND USVK_CORE_SOURCES
        src/usvk_dlss_nr.cpp
        src/dlssnr/nr_runtime.cpp
        src/dlssnr/nr_native_plan.cpp
    )
else()
    list(APPEND USVK_CORE_SOURCES src/usvk_nr_absent.c)
endif()

# What the library does to the vendors' files, and the parts of other projects it takes. All of it goes into the library.
if(USVK_BUILD_SETUP)
    add_subdirectory(upstream/dxil-spirv)
    add_subdirectory(upstream/glslang-16.7.0)
    file(GLOB USVK_ZSTD_SOURCES CONFIGURE_DEPENDS upstream/zstd-1.6.0/common/*.c upstream/zstd-1.6.0/decompress/*.c)
    add_library(usvk_zstd OBJECT ${USVK_ZSTD_SOURCES})
    target_compile_definitions(usvk_zstd PRIVATE ZSTD_DISABLE_ASM ZSTD_LEGACY_SUPPORT=0 ZSTDLIB_VISIBLE= ZSTDERRORLIB_VISIBLE=)
    # Their names are changed, as a game may hold another copy.
    foreach(part usvk_zstd=zstd-1.6.0/usvk_zstd_names.h usvk_dxil_spirv=dxil-spirv/usvk_dxil_names.h usvk_glslang=glslang-16.7.0/usvk_glslang_names.h)
        string(REPLACE "=" ";" part "${part}")
        list(GET part 0 target)
        list(GET part 1 names)
        set(names "${CMAKE_CURRENT_SOURCE_DIR}/upstream/${names}")
        if(MSVC)
            target_compile_options(${target} PRIVATE /w "/FI${names}")
        else()
            target_compile_options(${target} PRIVATE -w "SHELL:-include \"${names}\"")
        endif()
    endforeach()
    add_library(usvk_convert OBJECT
        src/setup/download.cpp
        src/setup/dlss.cpp
        src/setup/dlss5.cpp
        src/setup/dxil.cpp
        src/setup/fetch.cpp
        src/setup/fsr4.cpp
        src/setup/glsl.cpp
        src/setup/ptx.cpp
        src/setup/util.cpp
        src/setup/xess.cpp)
    target_include_directories(usvk_convert PRIVATE include src
        upstream/dxil-spirv upstream/glslang-16.7.0 upstream/zstd-1.6.0)
    # The converted weights must be the same on every machine.
    if(MSVC)
        target_compile_options(usvk_convert PRIVATE /fp:precise /utf-8)
    else()
        target_compile_options(usvk_convert PRIVATE -Wall -Wextra -ffp-contract=off)
    endif()
    set_target_properties(usvk_convert usvk_zstd usvk_dxil_spirv usvk_glslang PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        C_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON)
    set_target_properties(usvk_convert PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS OFF)
    set(USVK_SETUP_OBJECTS $<TARGET_OBJECTS:usvk_convert> $<TARGET_OBJECTS:usvk_zstd>
        $<TARGET_OBJECTS:usvk_dxil_spirv> $<TARGET_OBJECTS:usvk_glslang>)
    set(USVK_SETUP_LIBRARIES $<$<PLATFORM_ID:Windows>:winhttp> $<$<PLATFORM_ID:Android>:log>)
endif()

# Compiled once for the static library that games include and the shared one that can replace it.
add_library(usvk_objects OBJECT ${USVK_CORE_SOURCES})
add_library(usvk_vulkan STATIC $<TARGET_OBJECTS:usvk_objects> ${USVK_SETUP_OBJECTS})
add_library(UniversalScalers::Vulkan ALIAS usvk_vulkan)
set_target_properties(usvk_vulkan PROPERTIES EXPORT_NAME Vulkan LINKER_LANGUAGE CXX)
set_target_properties(usvk_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    C_STANDARD 11
    C_STANDARD_REQUIRED YES
    C_EXTENSIONS OFF
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
    CXX_EXTENSIONS OFF
)
target_compile_definitions(usvk_objects PRIVATE USVK_BUILDING_LIBRARY $<$<NOT:$<BOOL:${USVK_BUILD_SETUP}>>:USVK_NO_SETUP>)

target_include_directories(usvk_vulkan PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_include_directories(usvk_objects PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/dlssnr"
)
target_include_directories(usvk_objects SYSTEM PRIVATE
        "${FFX_2_3_0_ROOT}/api/include"
        "${FFX_2_3_0_ROOT}/api/internal"
        "${FFX_2_3_0_ROOT}/upscalers/fsr3/include"
        "${FFX_2_3_0_ROOT}/upscalers/fsr3/internal"
        "${FFX_2_3_0_ROOT}/framegeneration/fsr3/include"
        "${FFX_2_3_0_ROOT}/framegeneration/fsr3/internal"
)

target_link_libraries(usvk_objects PRIVATE ${USVK_VULKAN})
if(USVK_NO_LOADER)
    target_compile_definitions(usvk_objects PRIVATE USVK_NO_LOADER VK_NO_PROTOTYPES)
endif()
target_link_libraries(usvk_vulkan
    PUBLIC
        ${USVK_VULKAN}
    PRIVATE
        ${CMAKE_DL_LIBS}
        $<$<PLATFORM_ID:Linux>:m>
        $<$<PLATFORM_ID:Linux>:pthread>
        ${USVK_SETUP_LIBRARIES}
)

if(USVK_BUILD_SHARED)
    add_library(usvk_shared SHARED $<TARGET_OBJECTS:usvk_objects> ${USVK_SETUP_OBJECTS})
    set_target_properties(usvk_shared PROPERTIES
        OUTPUT_NAME universal_scalers
        LINKER_LANGUAGE CXX)
    if(MINGW)
        set_target_properties(usvk_shared PROPERTIES PREFIX "")
    endif()
    target_link_libraries(usvk_shared PRIVATE
        Vulkan::Vulkan ${CMAKE_DL_LIBS} $<$<PLATFORM_ID:Linux>:m> $<$<PLATFORM_ID:Linux>:pthread> ${USVK_SETUP_LIBRARIES})
    if(NOT WIN32 AND NOT APPLE)
        # Its functions must not be taken from the game that loads it.
        target_link_options(usvk_shared PRIVATE -Wl,-Bsymbolic -Wl,-z,defs)
    endif()
endif()

set(USVK_FFX_PRIVATE_DEFS
    FFX_VK_PORTABLE_NO_WATERMARK=1
    ffxAssertReport=usvkFfx316AssertReport
    ffxAssertSetPrintingCallback=usvkFfx316AssertSetPrintingCallback
    ffxFsr3UpscalerContextCreate=usvkFfx316Fsr3UpscalerContextCreate
    ffxFsr3UpscalerContextDestroy=usvkFfx316Fsr3UpscalerContextDestroy
    ffxFsr3UpscalerContextDispatch=usvkFfx316Fsr3UpscalerContextDispatch
    ffxFsr3UpscalerContextGenerateReactiveMask=usvkFfx316Fsr3UpscalerContextGenerateReactiveMask
    ffxFsr3UpscalerContextGetGpuMemoryUsage=usvkFfx316Fsr3UpscalerContextGetGpuMemoryUsage
    ffxFsr3UpscalerGetGpuMemoryUsage=usvkFfx316Fsr3UpscalerGetGpuMemoryUsage
    fsr3UpscalerGetPermutationBlobByIndex=usvkFfx316Fsr3UpscalerGetPermutationBlobByIndex
    fsr3UpscalerIsWave64=usvkFfx316Fsr3UpscalerIsWave64
    ffxFsr3UpscalerGetJitterOffset=usvkFfx316Fsr3UpscalerGetJitterOffset
    ffxFsr3UpscalerGetJitterPhaseCount=usvkFfx316Fsr3UpscalerGetJitterPhaseCount
    ffxFsr3UpscalerGetRenderResolutionFromQualityMode=usvkFfx316Fsr3UpscalerGetRenderResolutionFromQualityMode
    ffxFsr3UpscalerGetSharedResourceDescriptions=usvkFfx316Fsr3UpscalerGetSharedResourceDescriptions
    ffxFsr3UpscalerGetUpscaleRatioFromQualityMode=usvkFfx316Fsr3UpscalerGetUpscaleRatioFromQualityMode
    ffxFsr3UpscalerResourceIsNull=usvkFfx316Fsr3UpscalerResourceIsNull
    ffxFsr3UpscalerSetConstant=usvkFfx316Fsr3UpscalerSetConstant
    ffxFsr3UpscalerSetGlobalDebugMessage=usvkFfx316Fsr3UpscalerSetGlobalDebugMessage
    frameInterpolationGetPermutationBlobByIndex=usvkFfx316FrameInterpolationGetPermutationBlobByIndex
    frameInterpolationIsWave64=usvkFfx316FrameInterpolationIsWave64
    opticalflowGetPermutationBlobByIndex=usvkFfx316OpticalflowGetPermutationBlobByIndex
    opticalflowIsWave64=usvkFfx316OpticalflowIsWave64
    ffxFrameInterpolationContextCreate=usvkFfx316FrameInterpolationContextCreate
    ffxFrameInterpolationContextDestroy=usvkFfx316FrameInterpolationContextDestroy
    ffxFrameInterpolationContextEnqueueRefreshPipelineRequest=usvkFfx316FrameInterpolationContextEnqueueRefreshPipelineRequest
    ffxFrameInterpolationContextGetGpuMemoryUsage=usvkFfx316FrameInterpolationContextGetGpuMemoryUsage
    ffxFrameInterpolationDispatch=usvkFfx316FrameInterpolationDispatch
    ffxFrameInterpolationGetGpuMemoryUsage=usvkFfx316FrameInterpolationGetGpuMemoryUsage
    ffxFrameInterpolationGetSharedResourceDescriptions=usvkFfx316FrameInterpolationGetSharedResourceDescriptions
    ffxFrameInterpolationPrepare=usvkFfx316FrameInterpolationPrepare
    ffxFrameInterpolationResourceIsNull=usvkFfx316FrameInterpolationResourceIsNull
    ffxFrameInterpolationSetGlobalDebugMessage=usvkFfx316FrameInterpolationSetGlobalDebugMessage
    ffxOpticalflowContextCreate=usvkFfx316OpticalflowContextCreate
    ffxOpticalflowContextDestroy=usvkFfx316OpticalflowContextDestroy
    ffxOpticalflowContextDispatch=usvkFfx316OpticalflowContextDispatch
    ffxOpticalflowContextGetGpuMemoryUsage=usvkFfx316OpticalflowContextGetGpuMemoryUsage
    ffxOpticalflowGetGpuMemoryUsage=usvkFfx316OpticalflowGetGpuMemoryUsage
    ffxOpticalflowGetSharedResourceDescriptions=usvkFfx316OpticalflowGetSharedResourceDescriptions
    ffxOpticalflowResourceIsNull=usvkFfx316OpticalflowResourceIsNull
    ffxSharedContextGetGpuMemoryUsage=usvkFfx316SharedContextGetGpuMemoryUsage
    ffxPrintMessage=usvkFfx316PrintMessage
    ffxSafeReleaseCopyResource=usvkFfx316SafeReleaseCopyResource
    ffxSafeReleasePipeline=usvkFfx316SafeReleasePipeline
    ffxSafeReleaseResource=usvkFfx316SafeReleaseResource
    ffxSetPrintMessageCallback=usvkFfx316SetPrintMessageCallback
)

set_source_files_properties(${USVK_SDK2_SOURCES} PROPERTIES
    COMPILE_DEFINITIONS "${USVK_FFX_PRIVATE_DEFS}"
)
if(NOT MSVC)
    set_source_files_properties(${USVK_SDK2_SOURCES} PROPERTIES
        COMPILE_OPTIONS "-include;${CMAKE_CURRENT_SOURCE_DIR}/src/usvk_win32_compat.hpp"
    )
endif()

if(NOT MSVC)
    # VkFoo info{VK_STRUCTURE_TYPE_FOO} leaves the rest zero on purpose.
    target_compile_options(usvk_objects PRIVATE -Wall -Wextra $<$<COMPILE_LANGUAGE:CXX>:-Wno-missing-field-initializers>)
    set_source_files_properties(
        "${FFX_2_3_0_ROOT}/api/internal/ffx_assert.cpp"
        "${FFX_2_3_0_ROOT}/api/internal/ffx_message.cpp"
        "${FFX_2_3_0_ROOT}/api/internal/ffx_object_management.cpp"
        "${FFX_2_3_0_ROOT}/upscalers/fsr3/internal/ffx_fsr3upscaler.cpp"
        "${FFX_2_3_0_ROOT}/framegeneration/fsr3/internal/ffx_frameinterpolation.cpp"
        "${FFX_2_3_0_ROOT}/framegeneration/fsr3/internal/ffx_opticalflow.cpp"
        PROPERTIES COMPILE_FLAGS
        "-w" # AMD's own code
    )
endif()

if(USVK_BUILD_DLSS_NR)
    add_dependencies(usvk_objects usvk_dlssnr_shaders)
    set_source_files_properties(
        src/usvk_dlss_nr.cpp
        src/dlssnr/nr_runtime.cpp
        src/dlssnr/nr_native_plan.cpp
        PROPERTIES COMPILE_DEFINITIONS
        "NR_INT4=0;NR_GEMM_WIDE_MT=64;NR_GEMM_WIDE_NT=256;NR_GEMM_PROJ_MT=32;NR_GEMM_PROJ_NT=128;NR_PROJW_MIN_TOKENS=768;NR_GEMM_REMAP_HOST=1;NR_FFWD_WGW=4;NR_FFWD_GMAJOR=1;NR_UPSVIEW_VEC=1;NR_REPACK_VEC=1;NR_WIDE_UPS_MASK=7;NR_PERSIST_DF=1;NR_DS_FUSE=15;NR_DECUPS_VEC=16;NR_DECQ_SMALL=1;NR_PERSIST_DS_MASK=7;NR_PERSIST_UPS_MASK=7;NR_REPACK_FOLD=1;NR_STRAG_PCT=25;NR_PERSIST_ONE_MASK=6;NR_NOISE_FIELD=1;NR_FFWD_FM2_MIN_TOKENS=2560;NR_POST_ALPHA=1;NR_TCHAIN_TILES=1;USVK_DLSS_NR_DEFAULT_SHADER_DIR=\"${USVK_DLSS_NR_SHADER_OUTPUT_DIR}\""
    )
    if(NOT MSVC)
        set_source_files_properties(
            src/dlssnr/nr_runtime.cpp
            src/dlssnr/nr_native_plan.cpp
            PROPERTIES COMPILE_FLAGS
            "-Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers -Wno-unused-function -Wno-unused-variable"
        )
    endif()
endif()

# What the programs here link: they call Vulkan themselves too.
add_library(usvk_program INTERFACE)
target_link_libraries(usvk_program INTERFACE UniversalScalers::Vulkan)
if(USVK_NO_LOADER)
    target_link_libraries(usvk_program INTERFACE Vulkan::Vulkan)
    target_compile_definitions(usvk_program INTERFACE USVK_NO_LOADER)
endif()

# ----------------------------------------------------------------------------
# Tools & Examples
# ----------------------------------------------------------------------------
if(USVK_BUILD_PROBE)
    add_executable(usvk_capability_probe tools/capability_probe.c)
    target_link_libraries(usvk_capability_probe PRIVATE usvk_program)
    set_target_properties(usvk_capability_probe PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED YES
        C_EXTENSIONS OFF
    )
endif()

if(USVK_BUILD_SETUP)
    # From the library's objects rather than the library, so that it does not need Vulkan.
    add_executable(usvk_setup tools/usvk_setup.cpp src/usvk_store.cpp ${USVK_SETUP_OBJECTS})
    target_include_directories(usvk_setup PRIVATE include src)
    target_link_libraries(usvk_setup PRIVATE ${CMAKE_DL_LIBS} $<$<PLATFORM_ID:Linux>:pthread> ${USVK_SETUP_LIBRARIES})
    set_target_properties(usvk_setup PROPERTIES
        OUTPUT_NAME usvk-setup CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(usvk_setup PRIVATE /utf-8)
    else()
        target_compile_options(usvk_setup PRIVATE -Wall -Wextra)
        if(NOT APPLE)
            target_link_options(usvk_setup PRIVATE -s)
        endif()
        if(MINGW)
            target_link_options(usvk_setup PRIVATE -municode)
        endif()
    endif()
endif()

if(USVK_BUILD_EXAMPLES)
    add_executable(usvk_minimal_upscaler examples/minimal_upscaler/minimal_upscaler.c)
    target_link_libraries(usvk_minimal_upscaler PRIVATE usvk_program)
    set_target_properties(usvk_minimal_upscaler PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED YES
        C_EXTENSIONS OFF
    )
endif()

# ----------------------------------------------------------------------------
# Install / Export (ONLY UniversalScalers::Catalog and UniversalScalers::Vulkan)
# ----------------------------------------------------------------------------
if(USVK_INSTALL)
    install(TARGETS usvk_catalog usvk_vulkan
        EXPORT UniversalScalers_Vulkan-targets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
    if(USVK_BUILD_SETUP)
        install(TARGETS usvk_setup RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
        install(FILES upstream/zstd-1.6.0/LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/universal-scalers" RENAME zstd.txt)
        install(FILES upstream/dxil-spirv/LICENSES.txt DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/universal-scalers" RENAME dxil-spirv.txt)
        install(FILES upstream/glslang-16.7.0/LICENSE.txt DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/universal-scalers" RENAME glslang.txt)
    endif()
    install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
    install(EXPORT UniversalScalers_Vulkan-targets
        NAMESPACE UniversalScalers::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/UniversalScalers_Vulkan"
    )
    # What replaces the library inside a game: see README.md.
    if(USVK_BUILD_SHARED)
        install(TARGETS usvk_shared
            LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}/universal-scalers"
            RUNTIME DESTINATION "${CMAKE_INSTALL_LIBDIR}/universal-scalers")
        if(USVK_BUILD_DLSS_NR)
            install(DIRECTORY "${USVK_DLSS_NR_SHADER_OUTPUT_DIR}" DESTINATION "${CMAKE_INSTALL_LIBDIR}/universal-scalers")
        endif()
    endif()
    configure_package_config_file(
        cmake/UniversalScalers_VulkanConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/UniversalScalers_VulkanConfig.cmake"
        INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/UniversalScalers_Vulkan"
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/UniversalScalers_VulkanConfigVersion.cmake"
        VERSION "${PROJECT_VERSION}"
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/UniversalScalers_VulkanConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/UniversalScalers_VulkanConfigVersion.cmake"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/UniversalScalers_Vulkan"
    )
endif()

# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------
if(USVK_BUILD_TESTS)
    enable_testing()

    function(usvk_add_c_test name src)
        cmake_parse_arguments(ARG "INTERNAL" "" "LIBS" ${ARGN})
        add_executable(${name} ${src})
        set_target_properties(${name} PROPERTIES
            C_STANDARD 11
            C_STANDARD_REQUIRED YES
            C_EXTENSIONS OFF
        )
        if(ARG_LIBS)
            target_link_libraries(${name} PRIVATE ${ARG_LIBS})
        else()
            target_link_libraries(${name} PRIVATE usvk_program)
        endif()
        if(ARG_INTERNAL)
            target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
        endif()
        add_test(NAME ${name} COMMAND ${name})
    endfunction()

    function(usvk_add_cpp_test name src)
        cmake_parse_arguments(ARG "INTERNAL;SERIAL" "" "LIBS" ${ARGN})
        add_executable(${name} ${src})
        set_target_properties(${name} PROPERTIES
            CXX_STANDARD 17
            CXX_STANDARD_REQUIRED YES
            CXX_EXTENSIONS OFF
        )
        if(ARG_LIBS)
            target_link_libraries(${name} PRIVATE ${ARG_LIBS})
        else()
            target_link_libraries(${name} PRIVATE usvk_program)
        endif()
        if(ARG_INTERNAL)
            target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
        endif()
        add_test(NAME ${name} COMMAND ${name})
        if(ARG_SERIAL)
            set_tests_properties(${name} PROPERTIES RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
        endif()
    endfunction()

    usvk_add_c_test(usvk_catalog_test tests/usvk_catalog_test.c LIBS UniversalScalers::Catalog)
    usvk_add_c_test(usvk_types_test tests/usvk_types_test.c)
    usvk_add_cpp_test(usvk_setup_test tests/usvk_setup_test.cpp INTERNAL)
    set_target_properties(usvk_setup_test PROPERTIES CXX_STANDARD 20)
    if(NOT USVK_BUILD_SETUP)
        target_compile_definitions(usvk_setup_test PRIVATE USVK_NO_SETUP)
    endif()
    if(USVK_BUILD_SHARED)
        target_compile_definitions(usvk_setup_test PRIVATE USVK_TEST_SHARED_LIBRARY="$<TARGET_FILE:usvk_shared>")
        add_dependencies(usvk_setup_test usvk_shared)
    endif()
    add_test(NAME usvk_public_functions_listed
        COMMAND "${CMAKE_COMMAND}" "-DMODULE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_public_functions.cmake")
    usvk_add_cpp_test(usvk_vk_functions_test tests/usvk_vk_functions_test.cpp INTERNAL)
    if(USVK_NO_LOADER AND CMAKE_NM)
        add_test(NAME usvk_no_loader_symbols
            COMMAND "${CMAKE_COMMAND}" "-DNM=${CMAKE_NM}" "-DLIBRARY=$<TARGET_FILE:usvk_vulkan>"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_no_loader.cmake")
    endif()
    if(USVK_BUILD_SETUP AND CMAKE_NM AND NOT MSVC)
        add_test(NAME usvk_private_names
            COMMAND "${CMAKE_COMMAND}" "-DNM=${CMAKE_NM}" "-DLIBRARY=$<TARGET_FILE:usvk_vulkan>"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_private_names.cmake")
    endif()
    usvk_add_c_test(usvk_capabilities_test tests/usvk_capabilities_test.c)
    usvk_add_c_test(usvk_fsr4_assets_test tests/usvk_fsr4_assets_test.c)

    usvk_add_c_test(usvk_upscaler_test tests/usvk_upscaler_test.c)
    set_tests_properties(usvk_upscaler_test PROPERTIES RUN_SERIAL TRUE SKIP_RETURN_CODE 77)

    usvk_add_c_test(usvk_framegen_policy_test tests/usvk_framegen_policy_test.c)
    usvk_add_c_test(usvk_mlfg_test tests/usvk_mlfg_test.c INTERNAL)
    target_compile_definitions(usvk_mlfg_test PRIVATE
        USVK_MLFG_TEST_ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../baseq2"
    )
    set_tests_properties(usvk_mlfg_test PROPERTIES RUN_SERIAL TRUE SKIP_RETURN_CODE 77)

    usvk_add_cpp_test(usvk_framegen_smoke_rgba8_test tests/usvk_framegen_smoke_test.cpp SERIAL)
    usvk_add_cpp_test(usvk_framegen_smoke_rgba16f_test tests/usvk_framegen_smoke_test.cpp SERIAL)
    target_compile_definitions(usvk_framegen_smoke_rgba16f_test PRIVATE FSR316_SMOKE_RGBA16F=1)
    usvk_add_cpp_test(usvk_framegen_smoke_motion_test tests/usvk_framegen_smoke_test.cpp SERIAL)
    target_compile_definitions(usvk_framegen_smoke_motion_test PRIVATE FSR316_SMOKE_Q2RTX_MOTION=1)
    usvk_add_cpp_test(usvk_framegen_smoke_scrgb_test tests/usvk_framegen_smoke_test.cpp SERIAL)
    target_compile_definitions(usvk_framegen_smoke_scrgb_test PRIVATE FSR316_SMOKE_SCRGB=1)
    usvk_add_cpp_test(usvk_framegen_presenter_test tests/usvk_framegen_presenter_test.cpp SERIAL)

    usvk_add_c_test(usvk_sgsr2_test tests/usvk_sgsr2_test.c INTERNAL)
    set_tests_properties(usvk_sgsr2_test PROPERTIES RUN_SERIAL TRUE SKIP_RETURN_CODE 77)

    usvk_add_c_test(usvk_nis_test tests/usvk_nis_test.c INTERNAL)
    set_tests_properties(usvk_nis_test PROPERTIES RUN_SERIAL TRUE SKIP_RETURN_CODE 77)

    usvk_add_cpp_test(usvk_dlss45_test tests/usvk_dlss45_test.cpp INTERNAL)
    usvk_add_cpp_test(usvk_xefg_test tests/usvk_xefg_test.cpp INTERNAL)
    usvk_add_c_test(usvk_dlss_test tests/usvk_dlss_test.c INTERNAL)
    set_tests_properties(usvk_dlss_test PROPERTIES RUN_SERIAL TRUE SKIP_RETURN_CODE 77)

    usvk_add_c_test(usvk_xess_test tests/usvk_xess_test.c INTERNAL)
    usvk_add_c_test(usvk_xess_recovered_test tests/usvk_xess_recovered_test.c INTERNAL)
    set_tests_properties(usvk_xess_recovered_test PROPERTIES RUN_SERIAL TRUE SKIP_RETURN_CODE 77)

    add_executable(usvk_fsr3_bundle_test tests/usvk_fsr3_bundle_test.c)
    set_target_properties(usvk_fsr3_bundle_test PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS OFF)
    target_link_libraries(usvk_fsr3_bundle_test PRIVATE usvk_program)
    target_include_directories(usvk_fsr3_bundle_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/fsr3_spirv")
    add_test(NAME usvk_fsr3_bundle_test COMMAND usvk_fsr3_bundle_test "${CMAKE_CURRENT_BINARY_DIR}/fsr3_spirv")
    usvk_add_c_test(usvk_fsr3_reflection_test tests/usvk_fsr3_reflection_test.c INTERNAL)
    usvk_add_cpp_test(usvk_fsr3_bridge_test tests/usvk_fsr3_bridge_test.cpp INTERNAL SERIAL)
    set_target_properties(usvk_fsr3_bridge_test PROPERTIES CXX_STANDARD 20)
    target_include_directories(usvk_fsr3_bridge_test SYSTEM PRIVATE
        "${FFX_2_3_0_ROOT}/api/include"
        "${FFX_2_3_0_ROOT}/api/internal"
        "${FFX_2_3_0_ROOT}/upscalers/include"
        "${FFX_2_3_0_ROOT}/upscalers/fsr3/include"
        "${FFX_2_3_0_ROOT}/upscalers/fsr3/internal"
        "${FFX_2_3_0_ROOT}/framegeneration/fsr3/include"
        "${FFX_2_3_0_ROOT}/framegeneration/fsr3/internal"
    )
    target_compile_definitions(usvk_fsr3_bridge_test PRIVATE ${USVK_FFX_PRIVATE_DEFS})
    if(NOT MSVC)
        target_compile_options(usvk_fsr3_bridge_test PRIVATE
            -include "${CMAKE_CURRENT_SOURCE_DIR}/src/usvk_win32_compat.hpp"
        )
    endif()

    if(USVK_BUILD_DLSS_NR)
        usvk_add_cpp_test(usvk_dlss_nr_test tests/usvk_dlss_nr_test.cpp SERIAL)
        target_compile_definitions(usvk_dlss_nr_test PRIVATE
            USVK_DLSS_NR_TEST_MODEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../baseq2/dlss_models"
        )
    endif()

    foreach(quality_test usvk_upscale_quality usvk_framegen_quality)
        add_executable(${quality_test} tests/${quality_test}.cpp)
        set_target_properties(${quality_test} PROPERTIES
            CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS OFF)
        target_link_libraries(${quality_test} PRIVATE usvk_program)
        target_include_directories(${quality_test} PRIVATE src)
    endforeach()

    if(USVK_BUILD_EXAMPLES)
        add_test(NAME usvk_minimal_upscaler_test COMMAND usvk_minimal_upscaler)
    endif()

    find_path(VULKAN_INCLUDE_DIR NAMES vulkan/vulkan.h)
    add_test(NAME usvk_public_headers_self_contained
        COMMAND "${CMAKE_COMMAND}"
            "-DINCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-DVULKAN_INCLUDE_DIR=${VULKAN_INCLUDE_DIR}"
            "-DC_COMPILER=${CMAKE_C_COMPILER}"
            "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_public_headers.cmake"
    )
    add_test(NAME usvk_docs_and_tools
        COMMAND "${CMAKE_COMMAND}"
            "-DMODULE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_docs_and_tools.cmake"
    )
    add_test(NAME usvk_xess_conversion_source
        COMMAND "${CMAKE_COMMAND}"
            "-DFFX_VK_MODULE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/xess_conversion_source.cmake"
    )
    # Only the scripts that regenerate committed shaders are in Python.
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME usvk_normalize_spirv_bindings
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_normalize_spirv_bindings.py"
        )
    endif()

    add_test(NAME usvk_vendored_ffx_2_3_0_hashes
        COMMAND "${CMAKE_COMMAND}"
            "-DMANIFEST=${CMAKE_CURRENT_SOURCE_DIR}/upstream/ffx-2.3.0/CURRENT_SHA256SUMS"
            "-DBASE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/upstream/ffx-2.3.0"
            -DEXPECTED_COUNT=166
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_sha256.cmake"
    )

    find_program(USVK_SPIRV_VAL spirv-val)
    if(USVK_SPIRV_VAL)
        add_test(NAME usvk_fsr3_spirv_val
            COMMAND "${CMAKE_COMMAND}"
                "-DFOLDER=${CMAKE_CURRENT_BINARY_DIR}/fsr3_spirv"
                "-DVALIDATOR=${USVK_SPIRV_VAL}"
                -DEXPECTED_COUNT=29
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/validate_spirv.cmake"
        )
        set_tests_properties(usvk_fsr3_spirv_val PROPERTIES DEPENDS usvk_fsr3_bundle_test)
    endif()
endif()
