// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <filesystem>

namespace usvk {

// The folder of this library if it stands in for the one a game came with, otherwise empty.
const std::filesystem::path &replacementFolder();

} // namespace usvk
