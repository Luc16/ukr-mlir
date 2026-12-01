# Shared ukr-mlir kernel generation, sourced by iree_tile_bench.sh and
# gen_iree_ukr.sh. Run from the repository root.
#
# ukr_generate_ll <out-prefix> <mr> <nr> [generator args...]
#   Writes <out-prefix>.mlir, _transformed.mlir, _lowered.mlir and .ll; the
#   kernel is named after the basename of <out-prefix>. Same lowering as
#   blis_ukernel_generator.sh, plus -inline so a bare-pointer entry absorbs the
#   kernel and its memref descriptors.
#   Uses: ARCH, VEC_LEN, NUM_VECS, FMA_UNITS, FMA_LATENCY, LLVM_BIN, and
#   UKR_LAYOUT (row, the default, or col: vectors along M, see Ukernel.cpp).

ukr_generate_ll () {
    local D=$1 MR=$2 NR=$3; shift 3
    local NAME
    NAME=$(basename "$D")
    python3 scripts/blis_ukernel_generator.py $MR $NR f32 $ARCH ${UKR_LAYOUT:-row} f32 --name=$NAME "$@" > $D.mlir
    ./build/bin/transform-opt \
        -transform=test/ukernel_transform.mlir \
        --is-rvv=false \
        --vec-len=$VEC_LEN \
        --num-vecs=$NUM_VECS \
        --fma-units=$FMA_UNITS \
        --fma-latency=$FMA_LATENCY \
        $D.mlir > ${D}_transformed.mlir
    ${LLVM_BIN}mlir-opt \
        -inline \
        -canonicalize \
        -one-shot-bufferize="bufferize-function-boundaries" \
        -convert-linalg-to-loops \
        -lower-vector-multi-reduction \
        -convert-vector-to-scf \
        -convert-vector-to-llvm \
        -convert-scf-to-cf \
        -expand-strided-metadata \
        -cse \
        -loop-invariant-code-motion \
        -memref-expand \
        -normalize-memrefs \
        -lower-affine \
        -convert-math-to-llvm \
        -convert-arith-to-llvm \
        -convert-cf-to-llvm \
        -convert-ub-to-llvm \
        -finalize-memref-to-llvm \
        -convert-func-to-llvm \
        -reconcile-unrealized-casts \
        -canonicalize \
        ${D}_transformed.mlir > ${D}_lowered.mlir
    ${LLVM_BIN}mlir-translate -mlir-to-llvmir ${D}_lowered.mlir > $D.ll
}
