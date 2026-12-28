#!/usr/bin/env bash
# Standalone Release Packaging Script for UniversalScalers-Vulkan
# Builds, tests, installs, and generates distributable release archives (.tar.gz, .zip, sha256)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build/release_pkg"
OUTPUT_DIR="${ROOT_DIR}/dist"
BUILD_TYPE="Release"

show_help() {
    cat <<EOF
Usage: $0 [options]

Options:
  -o, --output-dir DIR   Directory where release archives will be stored (default: ${OUTPUT_DIR})
  -b, --build-dir DIR    Build directory (default: ${BUILD_DIR})
  -t, --build-type TYPE  CMake build type (default: ${BUILD_TYPE})
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -o|--output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -b|--build-dir)
            BUILD_DIR="$2"
            shift 2
            ;;
        -t|--build-type)
            BUILD_TYPE="$2"
            shift 2
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            echo "[-] Unknown option: $1" >&2
            show_help
            exit 1
            ;;
    esac
done

echo "======================================================================="
echo "       UniversalScalers-Vulkan Standalone Release Packaging Automation              "
echo "======================================================================="
echo "Source Directory : ${ROOT_DIR}"
echo "Build Directory  : ${BUILD_DIR}"
echo "Output Directory : ${OUTPUT_DIR}"
echo "Build Type       : ${BUILD_TYPE}"
echo "======================================================================="

# Clean build directory
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
mkdir -p "${OUTPUT_DIR}"

# Step 1: Configure standalone UniversalScalers-Vulkan
echo "[*] Configuring standalone UniversalScalers-Vulkan with CMake..."
cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DUSVK_BUILD_TESTS=ON \
    -DUSVK_INSTALL=ON \
    -DUSVK_BUILD_PROBE=ON

# Step 2: Build all targets
echo "[*] Building all libraries and samples (-j$(nproc))..."
cmake --build "${BUILD_DIR}" -j"$(nproc)"

# Step 3: Run full standalone test suite
echo "[*] Running standalone CTest suite..."
ctest --test-dir "${BUILD_DIR}" --output-on-failure

# Step 4: Install into a versioned folder and archive it
VERSION=$(sed -n 's/^#define USVK_API_VERSION_[A-Z]* *\([0-9]*\).*/\1/p' "${ROOT_DIR}/include/usvk_catalog.h" | paste -sd.)
NAME="UniversalScalers-Vulkan-${VERSION}"
echo "[*] Creating ${NAME} archives..."
cmake --install "${BUILD_DIR}" --prefix "${BUILD_DIR}/${NAME}"
cp "${ROOT_DIR}"/{LICENSE.txt,NOTICE.md,README.md,INTEGRATION_GUIDE.md,UPSTREAM.md} "${BUILD_DIR}/${NAME}/"
tar -C "${BUILD_DIR}" -czf "${OUTPUT_DIR}/${NAME}.tar.gz" "${NAME}"
(cd "${BUILD_DIR}" && cmake -E tar cf "${OUTPUT_DIR}/${NAME}.zip" --format=zip "${NAME}")

# Step 5: Generate SHA-256 checksums
echo "[*] Computing SHA256 checksums..."
(
    cd "${OUTPUT_DIR}"
    sha256sum UniversalScalers-Vulkan-*.tar.gz UniversalScalers-Vulkan-*.zip > SHA256SUMS.txt
)

echo "======================================================================="
echo "[+] Standalone Release Packaging Complete!"
echo "Artifacts generated in ${OUTPUT_DIR}:"
ls -lh "${OUTPUT_DIR}"
echo "======================================================================="
