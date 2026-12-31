# The GLSL to SPIR-V part of glslang 16.7.0 (https://github.com/KhronosGroup/glslang), unmodified. See LICENSE.txt.
file(GLOB sources CONFIGURE_DEPENDS SPIRV/*.cpp glslang/GenericCodeGen/*.cpp glslang/MachineIndependent/*.cpp
    glslang/MachineIndependent/preprocessor/*.cpp glslang/ResourceLimits/*.cpp)
if(WIN32)
    list(APPEND sources glslang/OSDependent/Windows/ossource.cpp)
else()
    list(APPEND sources glslang/OSDependent/Unix/ossource.cpp)
endif()
add_library(usvk_glslang OBJECT EXCLUDE_FROM_ALL ${sources})
target_include_directories(usvk_glslang PUBLIC .)
target_compile_definitions(usvk_glslang PRIVATE ENABLE_SPIRV ENABLE_OPT=0
    $<IF:$<BOOL:${WIN32}>,GLSLANG_OSINCLUDE_WIN32,GLSLANG_OSINCLUDE_UNIX>)
set_target_properties(usvk_glslang PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED YES)
if(MSVC)
    target_compile_definitions(usvk_glslang PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
    target_compile_options(usvk_glslang PRIVATE /w)
else()
    target_compile_options(usvk_glslang PRIVATE -w -fno-exceptions -fno-rtti)
endif()
