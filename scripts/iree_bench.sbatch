#!/bin/bash
# Slurm wrapper for the end-to-end IREE comparison (configs B, C, C2; stage 1
# and 2, SUMMARY.md 5.A) on the sorgan cluster. Takes the whole node
# (--exclusive), records the machine, checks the generated kernels outside
# IREE, then runs scripts/iree_bench.py RUNS times with B prepacked (module
# constant), ARG_RUNS times with B as an argument and PARAM_RUNS times with B
# packed offline by IREE's parameter encoder. iree-run-module /
# iree-benchmark-module are pinned to PIN_CPU and use the caching device
# allocator (iree_bench.py's default); iree-compile uses the whole node.
#
#   sbatch -w sorgan-cpu1 --export=ALL,ISA=avx512 scripts/iree_bench.sbatch
#   sbatch -w sorgan-cpu6 --export=ALL,ISA=avx2   scripts/iree_bench.sbatch
#
# Environment: ISA (avx2|avx512), RUNS (default 3), ARG_RUNS (default 1),
# PARAM_RUNS (default 1),
# SHAPES (default test/iree_shapes/x86.csv), CONFIGS (default B,C,C2),
# REPS (default 10), PIN_CPU (default 0), LLVM_DIR (llc for the kernel check,
# default ~/llvm-project/build), CLANG_BIN, OUT (default
# results/iree_e2e_x86/<node>).
#SBATCH -J iree-e2e
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --exclusive
#SBATCH -t 08:00:00
#SBATCH -o tmp/slurm-%x-%N-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

ISA=${ISA:?set ISA=avx2|avx512}
RUNS=${RUNS:-3}
ARG_RUNS=${ARG_RUNS:-1}
PARAM_RUNS=${PARAM_RUNS:-1}
SHAPES=${SHAPES:-test/iree_shapes/x86.csv}
CONFIGS=${CONFIGS:-B,C,C2}
REPS=${REPS:-10}
PIN_CPU=${PIN_CPU:-0}
LLVM_DIR=${LLVM_DIR:-$HOME/llvm-project/build}
CLANG_BIN=${CLANG_BIN:-/spack/opt/spack/linux-x86_64_v3/llvm-19.1.7-eyv47zbamu4w2lz2lgyaqdd6mbwppf3i/bin}
NODE=$(hostname -s)
OUT=${OUT:-results/iree_e2e_x86/$NODE}
IREE_BIN=external/iree-build/tools
export PATH="$CLANG_BIN:$PATH"

mkdir -p "$OUT"
{
    echo "node: $NODE  isa: $ISA  pin cpu: $PIN_CPU  date: $(date -Is)"
    echo "ukr-mlir: $(git rev-parse --short HEAD)$(git diff --quiet || echo -dirty)"
    echo "iree: $(git -C external/iree rev-parse --short HEAD)$(git -C external/iree diff --quiet || echo -dirty)"
    echo "iree-compile: $($IREE_BIN/iree-compile --version | head -1)"
    echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a)"
    echo "no_turbo: $(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null || echo n/a)"
    lscpu
} > "$OUT/machine.txt"

echo ">> kernel check ($ISA) on $NODE" >&2
CC=clang scripts/iree_ukr_kernel_check.sh -I "$ISA" -l "$LLVM_DIR" -w "tmp/iree_ukr_check/${ISA}_$NODE" \
    2>&1 | tee "$OUT/kernel_check.log"

bench () {  # bench <csv> [extra args]
    local CSV=$1; shift
    python3 scripts/iree_bench.py --iree-bin "$IREE_BIN" -c "$CONFIGS" --shapes-file "$SHAPES" \
        -r "$REPS" --pin-cpu "$PIN_CPU" -w "tmp/iree_e2e/$NODE" -o "$CSV" "$@" \
        2>&1 | tee "${CSV%.csv}.log"
}
for i in $(seq 1 "$RUNS"); do
    echo ">> prepack B, run $i/$RUNS on $NODE" >&2
    bench "$OUT/prepackb_run_$i.csv" --prepack-b
done
for i in $(seq 1 "$ARG_RUNS"); do
    echo ">> B as argument, run $i/$ARG_RUNS on $NODE" >&2
    bench "$OUT/argb_run_$i.csv"
done
for i in $(seq 1 "$PARAM_RUNS"); do
    echo ">> B packed offline (parameter encoder), run $i/$PARAM_RUNS on $NODE" >&2
    bench "$OUT/paramb_run_$i.csv" --prepack-b param
done
echo ">> done: $OUT" >&2
