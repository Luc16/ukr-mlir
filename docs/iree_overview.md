# IREE for the ukr-mlir fork: a reading guide

This guide covers the IREE parts that matter for putting ukr-mlir kernels into IREE (config C, `SUMMARY.md` section 5.A). Paths like `compiler/...` and `runtime/...` are relative to `external/iree`, the fork on branch `ukr` at upstream `8071457`.

Images marked *(IREE)* are copied from IREE's own documentation (Apache 2.0). Images marked *(ours)* were drawn for this guide.

---

## 1. What IREE is

IREE is an MLIR-based compiler and runtime for ML models. It has two halves:
- **Compiler (`iree-compile`):** takes a model (from PyTorch, ONNX, JAX and others, or plain MLIR such as a single `linalg.matmul`) and produces a `.vmfb` module. The module holds a small host program, plus device code ("executables") for each piece of work ("dispatch").
- **Runtime:** loads the `.vmfb` and runs the host program, which launches the dispatches on a device through the HAL (Hardware Abstraction Layer).

![IREE architecture](img/iree_architecture.svg)
*(IREE) IREE's architecture. For this project we only need the **LLVM → CPU** path on the compiler side, and the **CPU** HAL driver plus the tools (`iree-run-module`, `iree-benchmark-module`) on the runtime side.*

How to read the picture for our purposes:
- **Left (importers, plugins):** ignored. We feed MLIR directly (`linalg.matmul`), and `scripts/build_iree.sh` turns the input plugins off.
- **Middle (the compiler):** whole-program phases come first: `flow` (cut the program into dispatches), `stream` (scheduling), `hal` (device interface), `VM` (the host program). Then **device code generation** for each dispatch. We work in two places:
  1. where a matmul gets its tile layout (data tiling), and
  2. where the CPU code generation for the `mmt4d` dispatch calls a micro-kernel.
- **Right (the runtime):** the VM runs the host program, and the HAL `local-sync` (1 thread) or `local-task` (thread pool) driver runs the CPU dispatches. Nothing there changes. We only use it to run and time modules.

---

## 2. Repository map

★★★ = we change it, ★★ = we read it or depend on it, ★ = useful background, blank = ignore.

| Path | What it is | Relevance |
|---|---|---|
| `runtime/src/iree/builtins/ukernel/` | The **micro-kernel library** ("ukernels"): mmt4d, pack, unpack, written in plain C | ★★★ |
| `runtime/src/iree/builtins/ukernel/arch/arm_64/`, `arch/x86_64/` | Per-ISA tile functions (`mmt4d_arm_64_base.c`, `mmt4d_x86_64_avx2_fma.c`, `mmt4d_x86_64_avx512_base.c`), tile selection (`*_entry_point.c`), and the CMake that builds the bitcode | ★★★ stage 1 |
| `runtime/src/iree/builtins/ukernel/mmt4d.c` | The outer M1×N1 loop (`iree_uk_mmt4d_using_tile_func`), the one `test/iree_tile_bench.c` copies | ★★ |
| `runtime/src/iree/builtins/ukernel/tools/` | IREE's own ukernel benchmarks and tests (`mmt4d_benchmark`, `e2e_matmul_benchmark`) | ★ |
| `compiler/src/iree/compiler/Codegen/ExternalInterfaces/CPUEncodingExternalModels.cpp` | **Which tile shape a matmul gets** on each CPU (`enumerateMatmulTileArm64`, `enumerateMatmulTileX86_64`, `chooseMatmulTile`) | ★★★ stage 2 |
| `compiler/src/iree/compiler/Codegen/Common/CPU/CPULowerToUKernels.cpp` | Rewrites `linalg.mmt4d` (and pack/unpack) into a call to `iree_uk_mmt4d` | ★★ |
| `compiler/src/iree/compiler/Codegen/Common/MaterializeEncoding*.cpp` | Turns "this tensor is a matmul LHS" into actual `linalg.pack` + `linalg.mmt4d` + `linalg.unpack` ops | ★★ |
| `compiler/src/iree/compiler/Codegen/LLVMCPU/` | The CPU code generation pipeline (tiling to workgroups, vectorisation, lowering to LLVM) | ★ |
| `compiler/plugins/target/LLVMCPU/` | The LLVM CPU target. `builtins/UKernel.cpp` loads the **ukernel bitcode embedded in `iree-compile`** and links it into each dispatch | ★★ |
| `compiler/src/iree/compiler/DispatchCreation/`, `GlobalOptimization/` | Where data tiling starts (`SetEncoding.cpp`) | ★ |
| `compiler/src/iree/compiler/Dialect/Encoding/` | The encoding attributes that carry the data-tiling information | ★ |
| `runtime/src/iree/hal/drivers/local_sync`, `local_task`, `runtime/src/iree/hal/local/` | CPU HAL drivers and the loader for the compiled dispatches | ★ |
| `runtime/src/iree/tooling/`, `tools/` | `iree-run-module`, `iree-benchmark-module`, and the code behind them | ★ |
| `build_tools/cmake/iree_bitcode_library.cmake` | The CMake functions that compile C to bitcode and link bitcode files | ★★ stage 1 |
| `docs/website/docs/` | IREE's documentation, blog posts included (see section 9) | ★ |
| `third_party/llvm-project` | IREE's bundled LLVM/MLIR (2026-11-17) | builds only |
| GPU code (`Codegen/LLVMGPU`, `SPIRV`, HIP/CUDA/Vulkan drivers), Python bindings, importers | | ignore |

---

## 3. How IREE compiles a matmul: data tiling

On CPU, IREE doesn't run a matmul on row-major matrices. It **data-tiles** it:
- It rewrites the operands into a tiled layout, so a micro-kernel can stream through contiguous memory.
- The rewritten matmul is a `linalg.mmt4d`.
- This is the same idea as BLIS packing.

![Data-tiling overview](img/iree_data_tiling_overview.png)
*(IREE, from the "Data-Tiling Walkthrough" blog post) The phases that data tiling goes through.*

- **SetEncoding:** each matmul operand gets an encoding attribute that says what it is (LHS, RHS, accumulator, element types, matmul sizes). Nothing is laid out yet.
- **SpecializeEncoding (stream):** once the target device is known, the encoding is resolved for that device. Buffer sizes now account for padding.
- **MaterializeEncoding (code generation):** the encoding becomes real ops. Each operand is `linalg.pack`ed into a 4-D tiled tensor, the matmul becomes `linalg.mmt4d`, and the result is `linalg.unpack`ed. **The tile shape M0×N0×K0 is chosen here** (section 4).

### The mmt4d layout

The "t" in mmt4d means the RHS is transposed: both operands are traversed row-wise. The two pictures below use a 4×4 matrix with 2×2 tiles. Each cell shows the element's memory offset.

![Row-major matrices, tiles not contiguous](img/iree_mmt4d_4x4_tiled.png)
*(IREE, from "Matrix Multiplication with MMT4D") Plain row-major layout. The elements of one tile are scattered, so every tile load is strided.*

![Packed 4-D layout, tiles contiguous](img/iree_mmt4d_4x4_packed.png)
*(IREE) After packing, each tile is contiguous, and the kernel reads two contiguous streams: an LHS panel and an RHS panel.*

![pack = reshape + transpose](img/iree_mmt4d_graph_flow.svg)
*(IREE) Packing is a reshape followed by a transpose. The mmt4d result is turned back into a normal matrix the same way.*

### Names used in IREE (and how they map to BLIS)

For f32, `K0 = 1`, so:

| IREE | Meaning | BLIS / ukr-mlir |
|---|---|---|
| `M0`, `N0` | Tile size (rows, columns) | `mr`, `nr` |
| `M1`, `N1`, `K1` | Number of tiles along M and N, and K steps (= K for f32) | loops around the micro-kernel, `k` |
| LHS panel `[K1][M0]` | Contiguous, one per tile row | packed A, `k × mr` |
| RHS panel `[K1][N0]` | Contiguous, one per tile column | packed B, `k × nr` |
| Output tile `M0×N0` | Row-major and contiguous, so `ldc = N0` | C micro-tile |
| `ACCUMULATE` flag | Start from the existing output or from zero | `beta ∈ {1, 0}`. There is no alpha |

This is why ukr-mlir kernels with `--entry=bare` fit in as tile functions with no glue except reading K and the accumulate flag.

---

## 4. How the tile shape is chosen

This is the part stage 2 changes, and it works a little differently from what `SUMMARY.md` assumed (see the box at the end of this section).

1. **`enumerateMatmulTile<Arch>()` lists the candidate tiles.** For f32:

   | Target | Candidates (M0×N0×K0) |
   |---|---|
   | arm64 (NEON) | 8×8×1, 4×8×1, 2×8×1, 1×8×1 |
   | x86-64 AVX2 (`+avx`) | 8×8×1, 4×8×1, 2×8×1, 1×8×1 |
   | x86-64 AVX-512 (`+avx512f`) | 16×16×1, 8×16×1, 4×16×1, 2×16×1, 1×16×1 |

2. **`getPo2MatmulNarrowDim()` finds the narrow dimension.** It takes the smaller **static** dimension of M and N and rounds it up to a power of two. If both are dynamic, there's no narrow dimension.
3. **`chooseMatmulTile()` rates the candidates.**
   - A tile with M0 larger than the rounded narrow size gets a padding penalty.
   - Among the tiles with the lowest penalty, the largest M0·N0·K0 wins.
   - A narrow N is handled by transposing the matmul, so only narrow-M tiles are listed.

**Result: one tile shape per matmul, fixed at compile time.** Examples on arm64 f32:

| Matmul M (static) | Rounded | Chosen tile | Padding rows per tile |
|---|---|---|---|
| 1 | 1 | 1×8 | 0 |
| 2 | 2 | 2×8 | 0 |
| 3 | 4 | 4×8 | 1 (25% wasted) |
| 5 | 8 | 8×8 | 3 (37.5% wasted) |
| 7 | 8 | 8×8 | 1 |
| 1000 or dynamic | none / large | 8×8 | the last tile row is padded from 1000 to 1008 |

> **Correction to `SUMMARY.md`.** IREE does **not** split the M remainder into smaller tiles. The remainder is padded by `linalg.pack`. The narrow 1/2/4-row tiles are used only when the whole matmul has a small static M (or N): decode-style or GEMV-like shapes, or batch-1 layers.
> - **Stage 1** (K-split on IREE's narrow tiles) helps only those small-M matmuls. On large matmuls stage 1 is roughly a no-op, because IREE's 8×8 / 16×16 tiles already have enough accumulators.
> - **Stage 2:** exact narrow tiles (3, 5, 6, 7 rows) remove the padding waste in the table above. The larger tiles (8×12, 6×16, 12×32) are where large matmuls can gain.

---

## 5. From `linalg.mmt4d` to the tile function

![Path of a matmul through IREE](img/matmul_path.svg)
*(ours) The path of an f32 matmul with data tiling and ukernels on, and where the two stages change it.*

Step by step:
1. **Three dispatches.** After data tiling, the matmul is three dispatches: pack, mmt4d, unpack. If the RHS is a constant (weights), its pack can run once ahead of time instead of on every call.
2. **The mmt4d dispatch.**
   - Code generation tiles the dispatch into workgroups, so each workgroup owns a block of output tiles.
   - With `--iree-llvmcpu-enable-ukernels=mmt4d`, `CPULowerToUKernels` replaces the block's `linalg.mmt4d` with a call to `iree_uk_mmt4d(params)`.
   - `params` holds the pointers, strides, M1/N1/K1, M0/N0/K0, flags and CPU feature bits.
3. **The bitcode link.**
   - `iree_uk_mmt4d` is not a function in a shared library. It is **LLVM bitcode embedded in `iree-compile`**: `ukernel_bitcode_<arch>.bc`, built from the C files in `arch/<arch>/` by `iree_bitcode_library` / `iree_link_bitcode`.
   - The LLVM CPU target links this bitcode into the dispatch, and LLVM inlines it, so constant `params` get folded.
   - The result is machine code inside the `.vmfb`.
   - **Consequence:** changing a ukernel means rebuilding `iree-compile` and recompiling the `.vmfb`. The runtime tools don't change.
4. **The runtime.**
   - `iree_uk_mmt4d_select_tile_func_arch()` picks the tile function that matches (element types, M0, N0, K0, CPU features).
   - If nothing matches and the `ALLOW_GENERIC_FALLBACK_TILE_FUNCTION` flag is set, it silently uses the generic scalar C tile (`mmt4d_tile_generic.c`). That's why config C needs a check that our function is the one being called.
   - `iree_uk_mmt4d_using_tile_func()` then runs the loop below.

![Runtime loop over tiles](img/mmt4d_runtime_loop.svg)
*(ours) The loop inside one workgroup. The tile function is the only part ukr-mlir replaces. This is exactly the loop `test/iree_tile_bench.c` copies, which is why the tile-level numbers should carry over to the mmt4d dispatch.*

**A possible shortcut, not checked yet.** The ukernel README says `iree-compile` can also take externally built ukernel bitcode. As far as the source shows, this works by attaching bitcode objects to the op, the mechanism the newer `inner_tiled` framework (`SUMMARY.md` 5.B) uses, rather than through a simple flag. If it works for `iree_uk_mmt4d`, kernels could be swapped without rebuilding `iree-compile`. It is worth a look after stage 1 works the plain way.

**The same C code is built twice.** The ukernel C files are built as LLVM bitcode (above, used by the LLVM CPU backend) and also as an ordinary C library (`iree_cc_library(arm_64 …)`), which is used by the VMVX backend and by IREE's ukernel tests and benchmarks. A change to `*_entry_point.c` must still compile and link in the plain C library, or be guarded so it only applies to the bitcode build.

---

## 6. The runtime side, briefly

- **`.vmfb`:** a FlatBuffer holding the VM bytecode for the host program, plus one executable per dispatch. For CPU, the executable is a small embedded ELF that IREE loads itself, without the system's dynamic loader.
- **HAL drivers:** `local-sync` runs dispatches on the calling thread (1 thread, what the tile-level results correspond to). `local-task` uses a task system with a thread pool, which spreads workgroups across cores.
- **Tools** (in `external/iree-build/tools/` once the build finishes):
  - `iree-compile`: MLIR → `.vmfb`
  - `iree-run-module`: run one function with given inputs and print the outputs (correctness checks)
  - `iree-benchmark-module`: time one function using Google Benchmark (what `scripts/iree_bench.py` calls)
  - `iree-opt`: run individual passes on MLIR (for inspecting what the compiler does)
- **Tracy:** a profiler. Build with `scripts/build_iree.sh -T` to see how long each dispatch takes (pack vs mmt4d vs unpack).

---

## 7. Where the two stages touch the code

| Stage | File | Change |
|---|---|---|
| 1 | `runtime/src/iree/builtins/ukernel/arch/<arch>/ukr/*.ll` (new) | Generated ukr-mlir kernels, beta = 0 and beta = 1 variants |
| 1 | `runtime/src/iree/builtins/ukernel/arch/<arch>/mmt4d_<arch>_ukr.c` (new) | Wrappers with IREE's tile-function signature: read `params->K` and the `ACCUMULATE` flag |
| 1 | `runtime/src/iree/builtins/ukernel/arch/<arch>/CMakeLists.txt`, `ukernel/CMakeLists.txt` | Build and embed a second bitcode variant, `ukernel_bitcode_<arch>_ukr.bc`: entry points with `-DIREE_UK_USE_UKR`, plus the wrapper and the `.ll` files (llvm-link takes textual IR) |
| 1 | `compiler/plugins/target/LLVMCPU/builtins/UKernel.cpp` | `--iree-llvmcpu-ukr-tiles` loads the `_ukr` variant instead of the normal one |
| 1 | `runtime/src/iree/builtins/ukernel/arch/<arch>/mmt4d_<arch>_entry_point.c` | Select the ukr functions in `iree_uk_mmt4d_select_tile_func_arch` |
| 2 | `compiler/src/iree/compiler/Codegen/ExternalInterfaces/CPUEncodingExternalModels.cpp` | New tile shapes in `enumerateMatmulTileArm64` / `enumerateMatmulTileX86_64`. Check that `chooseMatmulTile` picks them for the intended M |
| 2 | `runtime/src/iree/builtins/ukernel/arch/<arch>/pack_*.c`, `unpack_*.c` | Only if Tracy shows the generic pack/unpack is too slow for the new M0/N0 |

---

## 8. Commands for looking inside

```bash
T=external/iree-build/tools

# Compile one matmul for the host CPU with data tiling and the mmt4d ukernel
$T/iree-compile matmul.mlir -o matmul.vmfb \
  --iree-hal-target-device=local --iree-hal-local-target-device-backends=llvm-cpu \
  --iree-llvmcpu-target-cpu=host \
  --iree-opt-data-tiling --iree-llvmcpu-enable-ukernels=mmt4d

# Same, but keep each dispatch's sources, LLVM IR, assembly and object files
#   --iree-hal-dump-executable-files-to=/tmp/dump
# then look in the dump for the mmt4d dispatch's .s file: check which tile function was inlined
#   (stage 1: look for the K-split reduction; IREE's own tiles don't have one)

# Print the IR after a given pass, for example to see the chosen tile (linalg.pack / linalg.mmt4d shapes):
#   --mlir-print-ir-after=iree-codegen-materialize-device-encoding --mlir-disable-threading

# Time it on 1 thread
$T/iree-benchmark-module --module=matmul.vmfb --device=local-sync \
  --function=matmul --input=64x256xf32 --input=256x512xf32
```

The flag and pass names were checked against this source tree (`8071457`).

---

## 9. Further reading (all inside `external/iree`)

- `docs/website/docs/blog/posts/mmt4d.md`: why mmt4d exists. The pack pictures above come from it.
- `docs/website/docs/blog/posts/data-tiling-walkthrough.md`: the encoding phases in detail. Long, but it is the reference for stage 2.
- `runtime/src/iree/builtins/ukernel/README.md`: the ukernel library's design, including why it is built as bitcode.
- `docs/website/docs/reference/glossary.md`: IREE terminology.
- `compiler/src/iree/compiler/Codegen/ExternalInterfaces/CPUEncodingExternalModels.cpp`: read `chooseMatmulTile` and `getMmt4dEncodingInfo` before stage 2.

## Glossary

- **Dispatch:** one unit of device work (one executable entry point), for example "pack the LHS" or "mmt4d".
- **Workgroup:** a slice of a dispatch's iteration space run by one thread. Here, a block of output tiles.
- **Encoding:** an attribute on a tensor type that says how it will be laid out ("matmul LHS, f32"). It is resolved to a concrete tile shape late, per device.
- **HAL:** Hardware Abstraction Layer. The device API: buffers, command buffers, executables.
- **VM / `.vmfb`:** IREE's small bytecode VM for the host program, and the module file it runs.
- **ukernel:** IREE's hand-written micro-kernel library (C, compiled to bitcode and inlined into dispatches).
- **Tile function:** one M0×N0×K0 kernel inside the ukernel library: the thing ukr-mlir replaces.
