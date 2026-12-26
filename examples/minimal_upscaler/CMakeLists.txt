cmake_minimum_required(VERSION 3.20)
project(usvk_minimal_upscaler C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT TARGET UniversalScalers::Vulkan)
    find_package(UniversalScalers_Vulkan CONFIG REQUIRED)
endif()

add_executable(usvk_minimal_upscaler minimal_upscaler.c)
target_link_libraries(usvk_minimal_upscaler PRIVATE UniversalScalers::Vulkan)
