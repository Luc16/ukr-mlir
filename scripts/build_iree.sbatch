#!/bin/bash
# Slurm wrapper for scripts/build_iree.sh on the sorgan cluster (x86 build of
# the IREE fork, SUMMARY.md 4.4). The tools it builds run on every x86 node.
#
#   sbatch -w sorgan-cpu1 scripts/build_iree.sbatch
#
# Environment: CLANG_BIN, CMAKE_BIN, NINJA_BIN, CCACHE_BIN (dirs; defaults are
# the spack / OpenHPC installs, which compute nodes see without `module`),
# BUILD_ARGS (passed to build_iree.sh), JOBS (parallel jobs, default 16).
#SBATCH -J iree-build
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --exclusive
#SBATCH -t 04:00:00
#SBATCH -o tmp/slurm-%x-%N-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

SPACK=/spack/opt/spack/linux-x86_64_v3
CLANG_BIN=${CLANG_BIN:-$SPACK/llvm-19.1.7-eyv47zbamu4w2lz2lgyaqdd6mbwppf3i/bin}
CMAKE_BIN=${CMAKE_BIN:-/opt/ohpc/pub/utils/cmake/4.3.1/bin}
NINJA_BIN=${NINJA_BIN:-$SPACK/ninja-1.13.2-m6ofjan6enjdvruxknyeursjxpisy6au/bin}
CCACHE_BIN=${CCACHE_BIN:-$SPACK/ccache-4.12.1-kchxlglzpzrddondw7yuso5rm75nc7oc/bin}
export PATH="$CLANG_BIN:$CMAKE_BIN:$NINJA_BIN:$CCACHE_BIN:$PATH"
# One job per core (48) runs a 94 GB node out of memory on the LLVM/MLIR files.
export CMAKE_BUILD_PARALLEL_LEVEL=${JOBS:-16}

echo ">> $(hostname -s), $(nproc) cores, $(clang --version | head -1), $(cmake --version | head -1)" >&2
# shellcheck disable=SC2086
time scripts/build_iree.sh ${BUILD_ARGS:-}
echo ">> done: external/iree-build/tools" >&2
