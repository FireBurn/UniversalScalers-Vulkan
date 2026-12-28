// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// Lets a newer build of this library stand in for the one inside a game. The public functions only pass their
// arguments on, through these tables, to the functions here or to those of the newer library.
#pragma once

#undef USVK_BUILDING_LIBRARY
#include "usvk.h"

#define USVK_CATALOG_FUNCTIONS
#define USVK_VULKAN_FUNCTIONS
extern "C" {
#define USVK_FUNCTION(result, name, parameters, arguments) result name##_REAL parameters;
#define USVK_VOID(name, parameters, arguments) void name##_REAL parameters;
#include "usvk_functions.inc"
#undef USVK_FUNCTION
#undef USVK_VOID
}
#undef USVK_CATALOG_FUNCTIONS
#undef USVK_VULKAN_FUNCTIONS

namespace usvk::dynapi {

#define USVK_FUNCTION(result, name, parameters, arguments) result (*name) parameters;
#define USVK_VOID(name, parameters, arguments) void (*name) parameters;
#define USVK_CATALOG_FUNCTIONS
struct CatalogTable {
#include "usvk_functions.inc"
};
#undef USVK_CATALOG_FUNCTIONS
#define USVK_VULKAN_FUNCTIONS
struct VulkanTable {
#include "usvk_functions.inc"
};
#undef USVK_VULKAN_FUNCTIONS
#undef USVK_FUNCTION
#undef USVK_VOID

const CatalogTable &catalog();
const VulkanTable &vulkan();

} // namespace usvk::dynapi
