#!/bin/bash
# Check the generated ukr kernels committed in the IREE fork (stage 1 and 2,
# SUMMARY.md 5.A) outside IREE: compile every ukr_<isa>_*.ll with llc for the
# host, link test/iree_ukr_kernel_check.c and compare b0/b1 against a
# double-precision reference. Run from the repository root.
#
# The .ll files need an llc at least as new as the LLVM that generated them
# (Apple's system clang is too old; use the ukr-mlir LLVM build).

set -euo pipefail

IREE_SRC="external/iree"
LLVM_DIR=""
ISA=""
CPU=""
WORK_DIR=""

function usage() {
    echo "Usage: $0 [options]" >&2
    echo "Options:" >&2
    echo "  -I <isa>     neon | avx2 | avx512 (default: neon on arm64, avx512 or avx2 on x86-64)" >&2
    echo "  -i <path>    IREE fork checkout (default: external/iree)" >&2
    echo "  -l <path>    Path to LLVM build dir with llc (default: llc on PATH)" >&2
    echo "  -c <cpu>     llc -mcpu (default: apple-m1 for neon, native on x86)" >&2
    echo "  -w <path>    Work directory (default: tmp/iree_ukr_check/<isa>)" >&2
    echo "  -h           Show help" >&2
    exit 1
}

while getopts "I:i:l:c:w:h" opt; do
    case $opt in
        I) ISA=$OPTARG ;;
        i) IREE_SRC=$OPTARG ;;
        l) LLVM_DIR=$OPTARG ;;
        c) CPU=$OPTARG ;;
        w) WORK_DIR=$OPTARG ;;
        h) usage ;;
        *) usage ;;
    esac
done

if [[ -z "$ISA" ]]; then
    case "$(uname -m)" in
        arm64|aarch64) ISA=neon ;;
        x86_64) if grep -qw avx512f /proc/cpuinfo 2>/dev/null; then ISA=avx512; else ISA=avx2; fi ;;
        *) echo "Unknown host $(uname -m); pass -I" >&2; exit 1 ;;
    esac
fi
case "$ISA" in
    neon)        IREE_ARCH=arm_64; CPU=${CPU:-apple-m1} ;;
    avx2|avx512) IREE_ARCH=x86_64; CPU=${CPU:-native} ;;
    *) echo "Unknown ISA: $ISA" >&2; usage ;;
esac
WORK_DIR=${WORK_DIR:-tmp/iree_ukr_check/$ISA}
LLC=llc
[[ -n "$LLVM_DIR" ]] && LLC="${LLVM_DIR%%/}/bin/llc"
CC=${CC:-cc}

KDIR="$IREE_SRC/runtime/src/iree/builtins/ukernel/arch/$IREE_ARCH/ukr"
mkdir -p "$WORK_DIR"
SHAPES=""
for f in "$KDIR"/ukr_${ISA}_*_b0.ll; do
    S=$(basename "$f" _b0.ll); S=${S#ukr_${ISA}_}
    SHAPES="$SHAPES X(${S%x*},${S#*x})"
done
[[ -z "$SHAPES" ]] && { echo "No ukr_${ISA}_*.ll in $KDIR" >&2; exit 1; }
echo ">> $ISA, llc -mcpu=$CPU, shapes:$SHAPES" >&2

OBJS=()
for f in "$KDIR"/ukr_${ISA}_*.ll; do
    O="$WORK_DIR/$(basename "$f" .ll).o"
    "$LLC" -O3 -mcpu="$CPU" -filetype=obj "$f" -o "$O"
    OBJS+=("$O")
done
"$CC" -O2 -DUKR_ISA="$ISA" -DUKR_SHAPES="$SHAPES" test/iree_ukr_kernel_check.c "${OBJS[@]}" \
    -o "$WORK_DIR/check" -lm 2>&1 | grep -v "no platform load command" >&2 || true
"$WORK_DIR/check"
