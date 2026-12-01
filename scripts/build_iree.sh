#!/bin/bash
# Configure and build the IREE fork in external/iree (config C, SUMMARY.md 5.C).
# Only what the CPU experiments need: the LLVMCPU backend, the local-sync and
# local-task drivers, and the compile/run/benchmark tools. Input plugins,
# tests and samples are off.

set -euo pipefail

IREE_SRC="external/iree"
BUILD_DIR="external/iree-build"
BUILD_TYPE="Release"
ASSERTIONS="ON"
TRACING="OFF"
CONFIGURE_ONLY=0
TARGETS=(iree-compile iree-opt iree-run-module iree-benchmark-module iree-encode-parameters iree-dump-parameters iree-create-parameters)

function usage() {
    echo "Usage: $0 [options]" >&2
    echo "Options:" >&2
    echo "  -i <path>    IREE source checkout (default: external/iree)" >&2
    echo "  -b <path>    Build directory (default: external/iree-build)" >&2
    echo "  -t <type>    CMake build type (default: Release)" >&2
    echo "  -A           Turn assertions off (default: on)" >&2
    echo "  -T           Enable Tracy runtime tracing (for pack/unpack share)" >&2
    echo "  -C           Configure only, do not build" >&2
    echo "  -h           Show help" >&2
    exit 1
}

while getopts "i:b:t:ATCh" opt; do
    case $opt in
        i) IREE_SRC=$OPTARG ;;
        b) BUILD_DIR=$OPTARG ;;
        t) BUILD_TYPE=$OPTARG ;;
        A) ASSERTIONS="OFF" ;;
        T) TRACING="ON" ;;
        C) CONFIGURE_ONLY=1 ;;
        h) usage ;;
        *) usage ;;
    esac
done

if [[ ! -f "$IREE_SRC/third_party/llvm-project/llvm/CMakeLists.txt" ]]; then
    echo "Submodules missing; run: git -C $IREE_SRC submodule update --init --depth 1 --jobs 8" >&2
    exit 1
fi

LAUNCHER=()
if command -v ccache >/dev/null; then
    LAUNCHER=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
fi

cmake -G Ninja -S "$IREE_SRC" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DCMAKE_C_COMPILER="${CC:-clang}" \
    -DCMAKE_CXX_COMPILER="${CXX:-clang++}" \
    "${LAUNCHER[@]}" \
    -DIREE_ENABLE_ASSERTIONS="$ASSERTIONS" \
    -DIREE_ENABLE_RUNTIME_TRACING="$TRACING" \
    -DIREE_BUILD_TESTS=OFF \
    -DIREE_BUILD_SAMPLES=OFF \
    -DIREE_BUILD_PYTHON_BINDINGS=OFF \
    -DIREE_INPUT_STABLEHLO=OFF \
    -DIREE_INPUT_TORCH=OFF \
    -DIREE_INPUT_TOSA=OFF \
    -DIREE_TARGET_BACKEND_DEFAULTS=OFF \
    -DIREE_TARGET_BACKEND_LLVM_CPU=ON \
    -DIREE_HAL_DRIVER_DEFAULTS=OFF \
    -DIREE_HAL_DRIVER_LOCAL_SYNC=ON \
    -DIREE_HAL_DRIVER_LOCAL_TASK=ON

if [[ $CONFIGURE_ONLY -eq 0 ]]; then
    cmake --build "$BUILD_DIR" --target "${TARGETS[@]}"
fi
