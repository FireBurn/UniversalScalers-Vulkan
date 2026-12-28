// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// Apart from the others so that a program may link UniversalScalers::Catalog as well.
#include "internal/usvk_dynapi.hpp"

extern "C" {
#define USVK_FUNCTION(result, name, parameters, arguments) \
    result name parameters { return usvk::dynapi::catalog().name arguments; }
#define USVK_VOID(name, parameters, arguments) \
    void name parameters { usvk::dynapi::catalog().name arguments; }
#define USVK_CATALOG_FUNCTIONS
#include "internal/usvk_functions.inc"
}
