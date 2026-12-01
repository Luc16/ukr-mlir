# ukr-mlir vs IREE: status and next steps (2026-11-21, model results 2026-11-30)

Branch `iree_compare`. The M4 and x86 tile-level work is committed (`adcab79`, `039de4b`). The background plan and Level-2 findings are in `plan.md`. This file covers what was built, the tile-level results on Apple M4 and on two x86 machines, and the next phase: ukr-mlir kernels inside a fork of IREE (section 5.A, set up in section 4.4). For how IREE compiles a matmul and where the fork changes it, see `docs/iree_overview.md`.

## 0. Takeaways so far

Tile-level only (one micro-kernel call inside IREE's M1×N1 outer loop), f32, 1 thread, IREE `8071457`, on three ISAs:

- **K-split on narrow tiles is the strongest and most consistent result.** IREE's 1/2/4-row tiles have too few accumulators to hide the FMA latency. The generator splits K over several accumulator sets, chosen from the machine model (FMA units × latency).
  - In warm mode, 1-row tiles get about 1.9–2.8× on M4, 1.8–2.1× on AVX2 and 1.6–1.7× on AVX-512.
  - ukr-v1 (no K-split) is at or below IREE on every tile, so the gain comes from the K-split.
- **Larger shapes than IREE ships beat IREE's largest tile:**
  - 8×12 vs 8×8: 1.06–1.10× on M4.
  - 6×16 vs 8×8: 1.2–1.35× on AVX2.
  - 12×32 vs 16×16: 1.4–1.6× on AVX-512, reaching 93–95% of the FMA peak.
  - On x86 the main cause is the ratio of loads to FMAs per K step, not register use as such:
    - AVX2 8×8 does 9 loads per 8 FMAs; 6×16 does 8 per 12.
    - x86 has only 2 load ports.
- **At the same shape ukr is also faster on AVX-512:** 16×16 is 1.18–1.32× IREE's 16×16 in warm mode. IREE's 16×16 drops sharply as K grows; the cause has not been measured.
- **What this does not show yet:**
  - End-to-end benefit. IREE picks tile shapes for more than the kernel: pack/unpack cost and padding waste. Some of the tile-level gain may disappear once those count.
  - IREE picks **one tile per matmul** at compile time and pads the M remainder; it never splits it into narrow tiles. The narrow tiles are used only when the whole matmul has a small static M (or N, by transposing). So the narrow-tile gains apply only to small-M matmuls (decode-style, GEMV-like), and large matmuls can gain only from larger tiles (see `docs/iree_overview.md`, section 4).
  - Whether IREE could simply add a K-split by hand (not tested).
  - The claim worth making: "the generator approach, with a machine-model-driven K-split and free choice of shape, beats IREE's hand-written tiles where they are weakest". The paper's original generator alone (ukr-v1) does not beat IREE.

Plots across all three architectures are in `plots/iree_tile_arch/`. Generate them with `python3 plots/plot_iree_tile_arch.py` (no venv needed, only matplotlib):
- `1_ksplit_narrow.png`: IREE vs ukr-v1 vs ukr on narrow tiles. One row per architecture, one column per K, warm mode.
- `2_larger_shapes.png`: IREE's largest tile vs ukr at the same shape and at the larger shape, warm and cold.
- `3_speedup_heatmap.png`: ukr / IREE for every tile, K and mode.

## 1. What was built

### Generator (`lib/Ukernel.cpp`, `include/Ukernel.h`)
- **Epilogue rewrite** (`EpilogueConfig`, `ScalarKind {Dynamic, Zero, One}`):
  - `beta = zero` never reads C.
  - Dynamic beta uses a single `scf.if (beta == 0)` around the whole epilogue.
  - The edge path is masked on both read and write.
  - Integer types use `muli`/`addi`.
- **Function attributes** read by `generateBLISUkernel`:
  - `ukernel_alpha` = `one | dynamic`
  - `ukernel_beta` = `zero | one | dynamic`
  - `ukernel_edges` = bool, default true
  - `ukernel_k_split` = 1..16
- **K-split:** `kSplit × numAccs` accumulators. Unrolled step `u` updates set `u % kSplit`, and a pairwise reduction tree runs after the K loop.
  - It is chosen automatically: double `kSplit` (up to 8) while `kSplit·numAccs < fma_units·fma_latency` and `2·kSplit·numAccs <= num_vecs − vecsPerStep − 2`.
  - `--k-split=1` restores the old behaviour.
  - On x86 (8 chains needed), every narrow tile reaches 8 accumulators. For example, 1×8 AVX2 gets kSplit = 8, and 4×16 AVX-512 gets kSplit = 2.
- **New `transform-opt` options:** `--num-vecs` (default 16), `--fma-units` (default 2), `--fma-latency` (default 5).
  - M4: 32 / 4 / 4
  - AVX2 (Coffee Lake): 16 / 2 / 4
  - AVX-512 (Cascade Lake): 32 / 2 / 4

### Generator front-ends
- `scripts/blis_ukernel_generator.py` options:
  - `--alpha=`, `--beta=`, `--edges=`, `--name=`, `--k-split=`
  - `--entry=bare`: emits `@{name}_tile(ptr out, ptr lhs, ptr rhs, i64 k)`. After `mlir-opt -inline -canonicalize`, it inlines the kernel, so no memref descriptors survive. It requires `alpha=one` and a static beta.
- `scripts/blis_ukernel_generator.sh` options: `-A` (alpha), `-B` (beta), `-E` (edges).

### Tile-level comparison with IREE ("Level 1")
- **`scripts/iree_tile_bench.sh`:** compiles IREE's mmt4d tile functions straight from `external/iree` (plain C, no IREE build needed), generates the ukr kernels, and builds and runs the harness.
  - **`-I neon|avx2|avx512`** picks the ISA. It is auto-detected if omitted. Each ISA sets its own:

    | ISA | IREE file | Shapes | Defaults `-a/-v/-r/-u/-t` |
    |---|---|---|---|
    | neon | `arm_64/mmt4d_arm_64_base.c` | IREE 1/2/4/8×8, extra 8×12, BLIS 8×8 | firestorm / 128 / 32 / 4 / 4 |
    | avx2 | `x86_64/mmt4d_x86_64_avx2_fma.c` | IREE 1/2/4/8×8, extra 6×16, BLIS 8×8 | haswell / 256 / 16 / 2 / 4 |
    | avx512 | `x86_64/mmt4d_x86_64_avx512_base.c` | IREE 1/2/4/8/16×16, extra 12×32 and 14×32, BLIS 16×16 | skx / 512 / 32 / 2 / 4 |

  - `-c` is the target CPU: `-mcpu` for clang on arm64, `-march` for clang on x86, and `-mcpu` for llc in both cases.
  - `-b` sets the build directory (default `tmp/iree_tile/build_<isa>`).
  - Benchmark arguments go after `--`.
- **`scripts/iree_tile_bench.sbatch`** (sorgan):
  - Takes the whole node with `--exclusive`.
  - Writes `machine.txt` (lscpu, governor, turbo, git revisions).
  - Does `RUNS` (default 5) runs into `results/iree_tile_x86/<node>/`.
- **`test/iree_tile_bench.c`:**
  - Uses the same outer loop as IREE's `iree_uk_mmt4d_using_tile_func`.
  - The ISA is chosen at compile time: `UKR_ISA_AVX2`, `UKR_ISA_AVX512`, or NEON on aarch64. Shape lists are the X-macros `IREE_SHAPES`, `UKR_EXTRA_SHAPES` and `BLIS_M0/N0`. If you add a shape, add it in both this file and the script.
  - Correctness check runs first.
  - FMA peak loop per ISA:
    - NEON: 20 chains, about 141 GFLOP/s.
    - AVX2: 12 ymm chains.
    - AVX-512: 16 zmm chains.
  - On Linux the process is pinned to one CPU with `sched_setaffinity` (the first allowed CPU, or `UKR_PIN_CPU`). On macOS it raises its QoS class instead.
  - Three modes: hot (1 tile), warm (8×8 tiles reused), cold (256 MB arena).
  - Samples are interleaved round-robin and reported as median, min, max and MAD. Output is CSV.
- **Kernel variants compared:**
  - `iree`: IREE's tiles
  - `ukr`: bare entry plus K-split, same shapes as IREE plus the extra ones
  - `ukr-v1`: C interface, no K-split
  - `ukr-blis`: dynamic alpha/beta and edges
- **Plots:**
  - `plots/plot_iree_tile.py --runs <dir> --out <dir>` (M4 only):
    - `plots/iree_tile/`: current results, from `tmp/iree_tile/runs_v2`
    - `plots/iree_tile_v1/`: first comparison, from `tmp/iree_tile/runs`
  - `plots/plot_iree_tile_arch.py`: all architectures (see section 0). The data directories are listed in `DEFAULT_ARCHS`.
- **Data:**
  - `results/iree_tile_m4/run_{1..5}.csv` holds the M4 runs behind section 2, copied from the Mac's `tmp/iree_tile/runs_v2`.
  - `results/iree_tile_x86/<node>/` holds the x86 runs, plus `machine.txt` and the logs.
  - The first M4 comparison (`plots/iree_tile_v1/`) is still only in `tmp/iree_tile/runs`.

Reproduce one M4 run:
```
scripts/iree_tile_bench.sh -o tmp/iree_tile/runs_v2/run_1.csv -- --k=64,256,1024 --modes=hot,warm,cold --reps=15
```

## 2. Results on Apple M4

Setup:
- IREE `8071457` (2026-11-18), f32, 1 thread, QoS user-interactive.
- 5 independent runs × 15 interleaved samples each. Values are the median of the per-run medians, in GFLOP/s.
- Measured FMA peak: 134–141 GFLOP/s.
- Run-to-run spread: at most 4.7%, and 23 of 252 rows are above 3%.

### Warm mode, no accumulate (the headline)

| Tile | K | IREE | ukr v1 (no K-split) | ukr (current) | ukr / IREE |
|---|---|---|---|---|---|
| 1×8 | 64 / 256 / 1024 | 35.3 / 24.8 / 21.0 | 32.7 / 23.9 / 18.7 | 68.6 / 70.4 / 51.7 | **1.9× / 2.8× / 2.5×** |
| 2×8 | 64 / 256 / 1024 | 57.6 / 42.3 / 36.7 | 50.2 / 40.7 / 36.1 | 101.1 / 110.0 / 89.2 | **1.8× / 2.6× / 2.4×** |
| 4×8 | 64 / 256 / 1024 | 91.2 / 72.7 / 68.4 | 80.4 / 70.3 / 67.1 | 116.4 / 116.9 / 114.9 | **1.28× / 1.6× / 1.7×** |
| 8×8 | 64 / 256 / 1024 | 119.3 / 117.3 / 115.9 | 116.6 / 116.5 / 114.8 | 117.9 / 116.6 / 116.1 | ~1.0× (tie) |
| 8×12 | 64 / 256 / 1024 | (vs IREE 8×8) | n/a | 126.8 / 127.1 / 126.5 | **1.06–1.10×** vs IREE 8×8 |

`ukr-blis` 8×8 (dynamic alpha/beta, edges on) gets 115–117 GFLOP/s warm. The generic BLIS-style signature costs almost nothing at 8×8.

Hot mode, no accumulate (K = 64 / 256 / 1024):
- **ukr / IREE:**
  - 1×8: 1.74 / 2.80 / 3.39×
  - 2×8: 1.74 / 2.61 / 3.11×
  - 4×8: 1.29 / 1.61 / 1.66×
  - 8×8: tie
  - 8×12 vs IREE 8×8: 1.07 / 1.09 / 1.09×
- **Why the gain grows with K in hot mode:** in warm mode, 1×8 drops at K=1024 because of the working set. In hot mode the working set stays small, so ukr 1×8 keeps rising (60.5 → 69.1 → 71.4 GFLOP/s) while IREE falls (34.8 → 24.7 → 21.1).

### Cold mode, no accumulate (256 MB arena)

| Tile | K = 64 / 256 / 1024: IREE | ukr |
|---|---|---|
| 1×8 | 32.5 / 23.6 / 20.3 | 56.9 / 56.7 / 47.0 |
| 2×8 | 52.7 / 40.4 / 35.7 | 85.0 / 90.1 / 83.3 |
| 4×8 | 78.5 / 68.8 / 67.3 | 96.6 / 106.8 / 111.5 |
| 8×8 | 109.6 / 113.1 / 112.6 | 108.5 / 112.5 / 113.0 |
| 8×12 | n/a | 117.0 / 122.4 / 123.9 |

### Accumulate path
- Warm and cold modes look the same as without accumulate.
- **Hot mode, accumulate:** IREE's narrow tiles drop sharply (for 1×8, 34.8 → 19.2 at K=64; 4×8: 89.6 → 66.1). The likely cause is a store-to-load dependency between consecutive calls on the same tile. ukr does not drop, because it reads C once in the epilogue. In the heatmap this is marked with `*`.

### Why (diagnosis)
- M4 FMA latency is 4 cycles and there are 4 FMA pipes, so about 16–20 independent chains are needed to reach peak.
- Measured: 1 / 2 / 4 / 8 / 16 / 20 chains gave 8.8 / 17.5 / 35 / 70 / 126 / 142 GFLOP/s.
- IREE's 1×8, 2×8 and 4×8 tiles have only 2, 4 and 8 accumulators, so they are latency-bound at about 17.5, 35 and 70 GFLOP/s per K-step chain. Old ukr was latency-bound the same way.
- **K-split explains almost all of the gain.**
  - Attribution test: the bare entry alone gives +7–16% on narrow tiles at K=64, and nothing elsewhere.
  - 8×12 (24 accumulators) and 8×8 (16) do not get a K-split. They already have enough chains.
- 1×8 at K=1024 warm (52 vs 71 hot) is limited by the memory and L1 working set, not by FMAs.

## 3. Results on x86 (sorgan, 2026-11-21)

Setup:
- Same IREE commit, harness and aggregation as on M4: 5 runs × 15 samples, median of per-run medians.
- Built with clang 19 and the sorgan MLIR build (`~/llvm-project/build`, 2026-03-30).
- Whole node (`--exclusive`), pinned to CPU 0.
- Governor `performance`, turbo on.

| Node | CPU | ISA, flags | Measured FMA peak |
|---|---|---|---|
| sorgan-cpu2 | Xeon Gold 6252 (Cascade Lake, 24C) | AVX-512, `-c cascadelake`, 32 regs / 2 FMA / lat 4 | 219–221 GFLOP/s (about 3.45 GHz AVX-512 clock) |
| sorgan-cpu6 | Xeon E-2224 (Coffee Lake, 4C) | AVX2, `-c skylake`, 16 regs / 2 FMA / lat 4 | 146 GFLOP/s (about 4.57 GHz) |
| sorgan-cpu5 | Xeon E-2244G (Coffee Lake, 4C/8T) | same as cpu6 | 143 GFLOP/s; ratios agree with cpu6 within a few % |

Run-to-run spread: the medians are stable. A few rows (hot mode, K=64) have one outlier run with up to 13–20% spread.

### AVX-512 (cpu2), warm mode, no accumulate, K = 64 / 256 / 1024

| Tile | IREE | ukr-v1 | ukr | ukr / IREE |
|---|---|---|---|---|
| 1×16 | 42.7 / 31.2 / 28.8 | 22.9 / 26.6 / 27.9 | 69.3 / 49.8 / 48.3 | **1.6–1.7×** |
| 2×16 | 68.8 / 57.9 / 55.4 | 44.4 / 52.8 / 55.7 | 97.8 / 88.3 / 84.9 | **1.4–1.5×** |
| 4×16 | 112.8 / 108.6 / 109.7 | 84.6 / 101.6 / 101.2 | 121.2 / 120.8 / 102.2 | 1.07 / 1.11 / 0.93× |
| 8×16 | 128.6 / 128.8 / 126.9 | 128.6 / 150.1 / 143.3 | 150.6 / 156.7 / 145.7 | 1.15–1.22× |
| 16×16 | 141.7 / 133.4 / 115.8 | 147.6 / 158.2 / 152.0 | 167.7 / 166.8 / 152.8 | 1.18–1.32× |
| **12×32** | (vs IREE 16×16) | n/a | **204.0 / 209.4 / 163.1** | **1.41–1.57×** |
| 14×32 | (vs IREE 16×16) | n/a | 155.7 / 158.8 / 141.1 | spills (see below) |

`ukr-blis` 16×16: 146–159 GFLOP/s warm, about the same as ukr-v1.

### AVX2 (cpu6), warm mode, no accumulate, K = 64 / 256 / 1024

| Tile | IREE | ukr-v1 | ukr | ukr / IREE |
|---|---|---|---|---|
| 1×8 | 29.0 / 19.9 / 18.6 | 14.8 / 17.2 / 18.0 | 61.6 / 39.6 / 33.6 | **1.8–2.1×** |
| 2×8 | 46.6 / 38.2 / 36.6 | 29.3 / 34.3 / 35.9 | 82.1 / 65.1 / 56.8 | **1.55–1.76×** |
| 4×8 | 76.3 / 72.1 / 69.7 | 58.2 / 68.2 / 70.0 | 98.6 / 88.6 / 74.8 | 1.07–1.29× |
| 8×8 | 114.5 / 106.9 / 93.1 | 100.6 / 110.1 / 95.6 | 120.4 / 114.6 / 96.8 | 1.04–1.07× |
| **6×16** | (vs IREE 8×8) | n/a | **138.8 / 140.0 / 125.5** | **1.21–1.35×** |

`ukr-blis` 8×8: 96–110 GFLOP/s warm, about the same as ukr-v1.

### Other modes and notes
- **Hot mode** shows the largest narrow-tile gains: up to 3.4× for 1×8 and 3.2× for 1×16 at K=256. 6×16 reaches 141–144 GFLOP/s, 97–98% of the AVX2 peak.
- **Cold mode** shrinks the gains to about 1.1–1.3×. AVX2 1×8 stays at 1.5–1.7× and 2×8 at about 1.45×.
- **Accumulate:** IREE's 1×16 drops in hot mode (33.8 → 27.8 at K=64), the same store-to-load effect as on M4 but weaker. ukr doesn't drop.
- **Narrow tiles at K=1024:** they become L1/L2-bandwidth bound, even in hot mode. 1×16 falls from 95 to 49 GFLOP/s, and 1×8 AVX2 from 64 to 39. On M4, 1×8 drops only in warm mode (70 → 52) and keeps rising in hot mode, so M4's bigger L1 (128 KB vs 32 KB) holds the K=1024 panel.
- **4×16 at K=1024 is about 6% slower than IREE** (kSplit = 2). This was judged acceptable for now; revisit if it shows up in full-matrix tests.
- **14×32 spills one accumulator inside the K loop.** 28 accumulators fit the generator's register budget (`num_vecs − vecsPerStep − 2`), but LLVM needs one more register, so 14×32 is slower than 12×32. The other kernels keep all accumulators in registers; their only stack traffic is setup in the C-interface wrapper, outside the K loop.
- **ukr-v1 is slower than IREE on narrow x86 tiles** (for example, 1×16 at K=64 warm: 22.9 vs 42.7). Part of that is the C-interface call overhead per tile, which the bare entry removes.

### Diagnosis (x86)
- Both machines measured an FMA latency of 4 cycles with 2 FMA ports, so 8 independent chains are needed.
- Microbenchmark on cpu5/6: 1 / 2 / 4 / 6 / 8 / 10 chains gave 0.25 / 0.50 / 1.00 / 1.50 / 2.00 / 2.00 FMA/cycle. A single long chain of back-to-back FMAs in one asm block reads 4.5–5 cycles on Coffee Lake, but kernels never run that pattern.
- IREE's narrow tiles have 1, 2 or 4 accumulators, so they are latency-bound at 1/8, 2/8 and 4/8 of peak.
- IREE's largest tiles have 8 accumulators (AVX2 8×8) and 16 (AVX-512 16×16). Each K step does one load per FMA, a broadcast plus the RHS load, so they run close to the 2-load-port limit.
- 6×16 and 12×32 use 2 RHS loads plus 6 or 12 broadcasts for 12 or 24 FMAs.

## 4. Setting up IREE for the tests

There are two IREE pieces, and the two test levels need different ones:

| Test | Needs | Builds IREE? |
|---|---|---|
| Tile level (`scripts/iree_tile_bench.sh`) | IREE **source** (only the C ukernel files) | No |
| Dispatch level (`scripts/iree_bench.py`, configs A/B/D) | IREE **compiler + runtime tools** (pip wheels) | No |
| Fork prototype (config C, section 5.A) | The fork in `external/iree`, **built from scratch** (section 4.4) | Yes |

Both test levels also need this repo's `transform-opt` (`./build.sh -l <llvm-build>`) and the LLVM tools from the same LLVM build (`mlir-opt`, `mlir-translate`, `llc`). Pass them with `-l`, or put them on `PATH`.

### 4.1 IREE source (tile-level comparison)
```bash
git submodule update --init external/iree   # the fork (section 4.4), no IREE submodules needed here
# Results in this file used upstream 8071457 (2026-11-18). The fork's `ukr` branch starts there
# and does not touch IREE's own tile files (mmt4d_*_base.c, mmt4d_x86_64_*.c).
# Or a small sparse checkout (what sorgan uses):
#   git clone --filter=blob:none --no-checkout https://github.com/iree-org/iree external/iree
#   git -C external/iree sparse-checkout set runtime/src/iree/builtins/ukernel runtime/src/iree/base runtime/src/iree/schemas
#   git -C external/iree checkout 80714577309e0530127e7e3943ff281d6253a209
```
- No submodules and no CMake. The script compiles only the one mmt4d file for the chosen ISA.
- It writes `config_<arch>.h` itself: it copies the `.h.in` with the `#cmakedefine` lines removed, which turns off the optional paths (fp16/bf16/dotprod/i8mm on arm, VNNI/BF16 on x86). f32 does not use them.
- `external/` is gitignored.

Run on M4:
```bash
scripts/iree_tile_bench.sh -l /path/to/llvm-project/build -- --check-only   # correctness only
for i in 1 2 3 4 5; do
  scripts/iree_tile_bench.sh -l /path/to/llvm-project/build \
      -o tmp/iree_tile/runs_v2/run_$i.csv -- --k=64,256,1024 --modes=hot,warm,cold --reps=15
done
.venv/bin/python plots/plot_iree_tile.py --runs tmp/iree_tile/runs_v2 --out plots/iree_tile
```
- Close other applications while it runs. The harness raises its QoS class on macOS. Each full run takes a few minutes.
- If the measured peak printed at the top of the log is far below about 140 GFLOP/s, the machine was busy or throttled. Rerun.
- If you add a kernel shape, add it in **both** places: the per-ISA `case` in `scripts/iree_tile_bench.sh` and the X-macros at the top of `test/iree_tile_bench.c`.

### 4.2 IREE tools (dispatch-level comparison)
```bash
python3 -m venv ~/iree-venv
~/iree-venv/bin/pip install --pre -f https://iree.dev/pip-release-links.html \
    iree-base-compiler iree-base-runtime numpy
python3 scripts/iree_bench.py --iree-bin ~/iree-venv/bin -c A,B,D -s 256,512,1024 -o tmp/iree/results.csv
```
- The `plan.md` numbers used `3.14.0rc20261115`. Pin it with `iree-base-compiler==3.14.0rc20261115 iree-base-runtime==3.14.0rc20261115`.
- **Local quirk (Mac):** this repo's `.venv` was copied from `~/Documents/UKernels/.venv`. Its `pip` still installs into the old venv, and `.venv/bin/python` cannot `import iree`. The IREE tools live in `~/Documents/UKernels/.venv/bin`. Pass that as `--iree-bin`, or make a fresh venv as above. Plotting only needs matplotlib, and the system `python3` on the Linux desktop works.
- Check that the flags still exist after an upgrade: `iree-compile --help | grep -E 'enable-ukernels|enable-llvm-ukernels|data-tiling'`.

### 4.3 x86 on sorgan (LSC Unicamp cluster)
- Access: `ssh sorgan` (jump host `lsc`), Slurm. CPU nodes are in partition `cpu`; cpu2 is also alone in `debug`.
  - cpu1–3: Xeon Gold 6252 (Cascade Lake, AVX-512). cpu3 also has an MI210 and is often allocated.
  - cpu5: Xeon E-2244G. cpu6: Xeon E-2224. Both are Coffee Lake, AVX2 only. **There is no Haswell node.**
  - bigmem: 32 cores.
- Already set up:
  - `~/ukr-mlir` (branch `iree_compare`; the x86 changes were copied over and are uncommitted there too)
  - sparse IREE at `8071457` in `external/iree`
  - `transform-opt` built against `~/llvm-project/build`
- The `module` command exists only on the login node, under `bash -lc`. Compute nodes don't have it, so the sbatch script puts spack's clang 19 on `PATH` directly.
- Run:
  ```bash
  cd ~/ukr-mlir
  sbatch -w sorgan-cpu2 --export=ALL,ISA=avx512,CPU=cascadelake scripts/iree_tile_bench.sbatch
  sbatch -w sorgan-cpu6 --export=ALL,ISA=avx2,CPU=skylake       scripts/iree_tile_bench.sbatch
  # results in results/iree_tile_x86/<node>/; copy back with
  #   rsync -a sorgan:ukr-mlir/results/iree_tile_x86/ results/iree_tile_x86/
  ```
  One job (5 runs) takes about 8–10 minutes. A correctness-only check: `srun -p cpu -w <node> bash -c "export PATH=<clang dir>:\$PATH; scripts/iree_tile_bench.sh -l ~/llvm-project/build -I avx2 -c skylake -- --check-only"`.
- **End-to-end (the fork, config B/C/C2):** a separate full clone at `~/ukr-mlir-iree` (ukr-mlir from GitHub plus the fork `Luc16/iree` branch `ukr` as `external/iree`), so `~/ukr-mlir` stays untouched. Uncommitted local changes are copied over with rsync.
  - The submodule checkout takes about 26 min on NFS; `git status` inside `external/iree` is also slow there.
  - Build: `sbatch -w sorgan-cpu1 scripts/build_iree.sbatch`, about 90 min from scratch with 16 jobs. One job per core (48) runs the 94 GB node out of memory, so `JOBS` defaults to 16.
  - Run: `sbatch -w sorgan-cpu1 --export=ALL,ISA=avx512 scripts/iree_bench.sbatch` and `sbatch -w sorgan-cpu6 --export=ALL,ISA=avx2 scripts/iree_bench.sbatch`. Each job runs the kernel check (`scripts/iree_ukr_kernel_check.sh`), then 3 prepack-B runs and 1 arg-B run of `test/iree_shapes/x86.csv` with configs B, C and C2, pinned to CPU 0 (`iree_bench.py --pin-cpu`). Results go to `results/iree_e2e_x86/<node>/`; a job takes about 65 min.

### 4.4 The IREE fork (config C)

**Git layout:**
- **Fork:** https://github.com/Luc16/iree. All IREE changes are commits on branch `ukr`, which starts at upstream `8071457`, the commit every result above used. In `external/iree`, `origin` is the fork and `upstream` is iree-org/iree.
- **Submodule:** ukr-mlir tracks the fork as a submodule at `external/iree` (`.gitmodules`, `branch = ukr`). Each ukr-mlir commit records the exact fork commit its results used.
  - Commit and push in `external/iree` first, then `git add external/iree` and commit in ukr-mlir.
  - Never push a ukr-mlir commit that points at a fork commit that isn't pushed yet. Nobody else could check it out.
- **Generated kernels:** the ukr-mlir script that generates them lives in ukr-mlir. Its output `.ll` files are committed in the fork, in `runtime/src/iree/builtins/ukernel/arch/<arch>/ukr/`.
  - The fork then builds without the ukr-mlir toolchain.
  - The fork's diff shows exactly which kernels were measured.
- **Ignored:** `external/iree-build` and everything else in `external/` stay gitignored. Only `external/iree` is tracked.
- **Newer IREE:** don't move to a newer upstream unless needed. To do it, run `git fetch upstream && git rebase upstream/main` on `ukr`, then rerun the tile benchmark, because IREE's baseline changes too.

**Fresh checkout:**
```bash
git submodule update --init external/iree
git -C external/iree checkout ukr        # the submodule starts on a detached HEAD
git -C external/iree remote add upstream https://github.com/iree-org/iree.git
git -C external/iree submodule update --init --depth 1 --jobs 8   # LLVM etc., about 3 min
scripts/build_iree.sh                    # configure and build, into external/iree-build
```
- **`scripts/build_iree.sh` configuration:**
  - Release with assertions on, ccache.
  - LLVMCPU backend only, local-sync and local-task drivers.
  - No input plugins, tests or samples.
  - `-T` enables Tracy, for the pack/unpack share.
  - `-C` only configures.
- **Tools** are in `external/iree-build/tools/`: `iree-compile`, `iree-opt`, `iree-run-module`, `iree-benchmark-module`.
- **Status:** built on the M4 on 2026-11-26. A 64×128×96 f32 matmul with `--iree-opt-data-tiling --iree-llvmcpu-enable-ukernels=mmt4d` runs correctly, and the dumped code calls `iree_uk_mmt4d` with IREE's 1/2/4/8×8 arm64 tiles linked in.
- **The ukernel is embedded in `iree-compile`.** With `--iree-llvmcpu-enable-ukernels=mmt4d`, the dispatch uses the ukernel **bitcode embedded in `iree-compile`**, not the runtime C library. That bitcode is built by `iree_bitcode_library` / `iree_link_bitcode` in `runtime/src/iree/builtins/ukernel/arch/<arch>/CMakeLists.txt`.
  - After a ukernel change, rebuild `iree-compile` (only the bitcode and the link step rerun) and recompile the `.vmfb`.
  - The runtime tools don't change.
- **LLVM versions:** IREE bundles LLVM `143db483` (2026-11-17), while ukr-mlir on the Mac is built against `~/Documents/llvm-project` `ba51c88` (2026-02-06).
  - `llvm-link` reads textual `.ll`, and newer LLVM normally parses older IR.
  - If it doesn't, build `transform-opt` against IREE's LLVM instead.
- **sorgan:** needs its own x86 build. Not done yet.
  - Check that the compute nodes have CMake ≥ 3.26 and Ninja.
  - Replace the sparse checkout there with the submodule.
  - Build inside an sbatch job with many cores.

## 5. Next steps

### A. Config C: ukr-mlir inside IREE (the fork)
Two stages, so the K-split effect and the shape effect stay separate.

**Stage 1: IREE's tile shapes, ukr tile functions.** Only the ukernel bitcode changes. The encoding and pack/unpack stay as they are in IREE.

Status 2026-11-27: **arm64 is done and working** (fork commit `e933af63f`). **x86 (AVX2, AVX-512) is done and working** (uncommitted in the fork); results in stage 2 below.

How it is built:
- **Kernels:** `scripts/gen_iree_ukr.sh -I <isa>` generates `ukr_<isa>_<M0>x<N0>_b{0,1}.ll` (bare entry, beta = 0 and beta = 1, K-split from the machine model) into `arch/<arch>/ukr/` in the fork.
  - The lowering is shared with the tile benchmark (`scripts/ukr_lower.sh`).
  - Each file starts with a comment recording the generator commit and the machine model.
- **Wrapper:** `arch/arm_64/mmt4d_arm_64_ukr.c` wraps each kernel as an IREE tile function. It reads `params->K` and `IREE_UK_FLAG_MMT4D_ACCUMULATE`, and provides `iree_uk_mmt4d_select_tile_func_arm_64_ukr`.
- **Selection:** `mmt4d_arm_64_entry_point.c` calls that selector under `#ifdef IREE_UK_USE_UKR`, and the ukr tiles override IREE's.
- **Two bitcode variants, one compiler.** `arch/arm_64/CMakeLists.txt` and `ukernel/CMakeLists.txt` build a second bitcode, `ukernel_bitcode_arm_64_ukr.bc`. It contains:
  - the entry points recompiled with `-DIREE_UK_USE_UKR`;
  - the wrapper;
  - the `.ll` files.

  Both variants are embedded in `iree-compile`.
- **Flag:** `iree-compile --iree-llvmcpu-ukr-tiles` loads the `_ukr` variant (`compiler/plugins/target/LLVMCPU/builtins/UKernel.cpp`). For an arch without one it fails with an error instead of falling back silently.
  - Config B = data tiling + `--iree-llvmcpu-enable-ukernels=mmt4d`.
  - Config C = the same flags + `--iree-llvmcpu-ukr-tiles`. Same binary, no rebuild to switch.
- **Rebuild after regenerating kernels:** `cmake --build external/iree-build --target iree-compile` (about 45 s). `llvm-link` warns that the `.ll` files have no data layout; this is harmless.

Verified on the M4:
- **Correct:** `scripts/iree_bench.py -c B,C` is correct for M = 1, 2, 3, 4, 8 (N = K = 1024) and for 256³. A matmul into an existing output is also correct for M = 1, 3 and 8, but it does **not** exercise the b1 kernels: IREE lowers `outs(%c)` as fill + mmt4d (b0) + a separate `arith.addf` of C, so only b0 is linked. The b1 kernels were checked directly with a standalone test (see stage 2).
- **ukr is the code that runs:** in the dump for M = 1, the ukr kernel is linked and the dispatch has 16 `fmla` (the K-split) vs 2 for B.
- **First timings** (1 thread, f32, 10 reps; these include packing B on every call):

  | M×N×K | B (IREE) | C (ukr) | C / B |
  |---|---|---|---|
  | 1×1024×1024 | 8.2 GFLOP/s | 11.2 | 1.37× |
  | 2×1024×1024 | 15.9 | 21.4 | 1.35× |
  | 3×1024×1024 (4×8 tile) | 22.8 | 28.0 | 1.23× |
  | 4×1024×1024 | 30.6 | 37.9 | 1.24× |
  | 8×1024×1024 | 55.9 | 56.1 | tie |
  | 256³ | 99.8 | 102.7 | tie |

  These gains are smaller than at tile level (2–2.8×), because packing the 1024×1024 RHS on every call is a large share of the time. The prepack-B results below remove that.

**Prepack B** (`iree_bench.py --prepack-b`, 2026-11-26).
- **What it does:** B is written into the module as a constant, like model weights.
- **What IREE does with it:** IREE hoists B's pack into an initializer that runs once at module load. This was checked in the `--compile-to=flow` output. Each call then packs only A and runs the mmt4d dispatch.
- **IREE's own route, `--prepack-b param`** (2026-11-27): the way IREE deploys weights. B is packed fully offline by IREE's parameter encoder:
  1. `iree-compile … --iree-parameter-encoder-output-file=enc.mlir` also writes an encoder module. It holds the constant B, the pack dispatch and the already-resolved layout (e.g. `innerTileSizes = [12, 1]` for the M4 C2 RHS).
  2. `iree-compile enc.mlir` (same flags), then `iree-encode-parameters --module=enc.vmfb --output=encoded=packed.irpa` runs it and writes the packed B (`encoded::parameter0`, with N padded to the tile).
  3. The main module no longer embeds B; it is run with `--parameters=encoded=packed.irpa`. No pack of B runs in the benchmarked process, not even at load.

  The per-call work is the same as with the constant (pack A, mmt4d + unpack), and so are the timings: 256³ on the M4 0.311 vs 0.310 ms, on sorgan within a few percent. Correct on all shapes tried. Needs `iree-encode-parameters`, now built by `scripts/build_iree.sh`. The encoder is the useful route when B is large (no 16 MB hex constant in the MLIR) or for models.
- **Device allocator:** since 2026-11-27, `iree_bench.py` and `iree_run_one.py` run with `--device_allocator=caching` (`--device-allocator ''` for IREE's default). See problem 3 in the x86 section: with the default allocator, glibc can return the per-call buffers to the OS and every call page-faults them back.

Preliminary M4 sweep: `test/iree_shapes/small_m.csv`, configs B and C, 1 thread, 10 reps, one run. The CSVs are `results/iree_e2e/m4_prelim_{argb,prepackb}.csv`. Values are ukr / IREE (C / B); all rows are correct.

| M | N×K = 1024×1024: arg B / **prepack B** | 4096×1024: arg / **prepack** | 1024×4096: arg / **prepack** |
|---|---|---|---|
| 1 | 1.37 / **2.69×** | 1.20 / **2.69×** | 1.30 / **2.72×** |
| 2 | 1.33 / **2.52×** | 1.21 / **2.56×** | 1.25 / **2.55×** |
| 3 (padded to a 4×8 tile) | 1.22 / **1.72×** | 1.16 / **1.75×** | 1.22 / **1.81×** |
| 4 | 1.22 / **1.73×** | 1.15 / **1.76×** | 1.18 / **1.74×** |
| 8 | 1.00 / 1.03× | 1.01 / 1.02× | 1.00 / 0.99× |

- **Large-M controls** (256³, 512³): ukr / IREE = 1.01–1.04× in both modes, i.e. a tie, as expected (8×8 tile, no K-split).
- **Prepacked, the end-to-end ratios match the tile level.** On M4 warm, the tile-level ratios were 1.9–2.8× (1×8 and 2×8) and 1.3–1.7× (4×8).
  - In absolute terms, ukr reaches 46–49 GFLOP/s at M = 1 (IREE 17–18) and 110–113 at M = 4 (IREE 63–64), about 80% of the measured FMA peak.
- **M = 3 shows the stage 2 case.** It runs on the 4×8 tile with one padded row, so ukr gets 80–86 GFLOP/s against 110 at M = 4. An exact 3×8 tile would remove that waste.

Remaining stage 1 steps:
1. **x86: done** (see "x86, stages 1 and 2" below).
2. **Prepack B: done** (above). Still to do: time the mmt4d dispatch alone, using the `*_benchmark.mlir` files that `--iree-hal-dump-executable-files-to` writes. This gives the pack share directly.
3. **Measure** small static M (1–4, plus 5–8 on AVX-512) with realistic K and N, the square sweep and the ResNet50 IM2ROW shapes. Repeat runs as for the tile-level results.

**Stage 2: new tile shapes.** This changes the encoding, so the pack/unpack layout changes too.

Status 2026-11-27: **arm64 is done and working** (fork commit `8e5126374`). **x86 is done and working** (uncommitted in the fork); see "x86, stages 1 and 2" below.

How it is built:
- **Flag:** `iree-compile --iree-llvmcpu-ukr-tile-shapes` (config **C2** in `iree_bench.py` / `iree_run_one.py`). It implies `--iree-llvmcpu-ukr-tiles`, so C2 links the same `_ukr` bitcode as C and differs only in the tile choice. Both flags now live in `compiler/src/iree/compiler/Codegen/Utils/CPUUtils.cpp` (`isUkrTilesEnabled()`, `isUkrTileShapesEnabled()`), because the encoding resolver and the bitcode loader (`UKernel.cpp`) both need them.
- **Tile choice:** `chooseUkrMatmulTile` in `Codegen/ExternalInterfaces/CPUEncodingExternalModels.cpp`, called from `getMmt4dEncodingInfo` before IREE's `chooseMatmulTile`. Only for arm64 f32×f32→f32 without scalable vectorization; everything else keeps IREE's choice.
  - Narrow dimension n = 1–7 (the real static size, not rounded up to a power of two): exact tile n×8. So M = 3 gets 3×8 instead of 4×8, and M = 5–7 get 5/6/7×8 instead of 8×8.
  - Otherwise (n ≥ 8, both dims large, or dynamic): 8×12.
  - Narrow N is transposed into narrow M, as IREE does, so the kernels always see M0 ≤ 8.
- **Kernels:** `gen_iree_ukr.sh -I neon` now generates 1/2/3/4/5/6/7/8×8 and 8×12 (18 `.ll` files). `mmt4d_arm_64_ukr.c` wraps them and its selector handles N0 = 8 (M0 = 1–8) and 8×12. With C (IREE's shapes) the extra kernels are linked but unused.
- **Pack/unpack:** with `--iree-llvmcpu-enable-ukernels=mmt4d` only mmt4d is a ukernel. Pack and unpack are codegen dispatches (no `iree_uk_pack`/`iree_uk_unpack` in the linked IR), so a new M0/N0 does not fall back to a slow generic pack ukernel; codegen emits the pack for whatever tile is chosen.

Verified on the M4:
- **Tile choice** (from `innerTileSizes` in `--compile-to=stream`): M = 3/5/7 → 3/5/7×8; M = 8, 256³, 100×200×50 → 8×12; 1024×3×1024 (narrow N) → 3×8 transposed. Without the flag, the choice is IREE's as before.
- **The ukr kernels run:** in the dumps, each dispatch references the expected `ukr_neon_<shape>_b0_tile` after optimization.
- **Kernel check:** a standalone C test calls all 18 kernels (b0 and b1) on packed panels for K ∈ {1, 2, 3, 7, 8, 9, 16, 33, 64, 257, 1024} against a double-precision reference: 198/198 ok. The kernels were compiled with the generator's `llc` (`-mcpu=apple-m1`); Apple's clang can't read this IR.
- **End to end:** all 93 rows of the sweep below are correct, and matmuls into an existing output are correct for 3×64×37, 5×40×64, 6×24×16, 7×80×33, 96×120×64 and 17×30×9.

Results: M4, prepack B, 1 thread, f32, 10 reps, one run (`test/iree_shapes/stage2.csv`, CSV in `results/iree_e2e/m4_stage2_prepackb.csv`). GFLOP/s for N×K = 1024×1024 / 4096×1024 / 1024×4096:

| M | C2 tile | B (IREE) | C (stage 1) | C2 (stage 2) | C2 / C | C2 / B |
|---|---|---|---|---|---|---|
| 1, 2, 4 | same as C | | | | 0.98–1.03× | as stage 1 |
| 3 | 3×8 (C: 4×8) | 47 / 49 / 48 | 80 / 84 / 86 | **96 / 98 / 97** | 1.14–1.20× | **2.0×** |
| 5 | 5×8 (C: 8×8) | 65 / 69 / 70 | 65 / 71 / 72 | **117 / 121 / 118** | **1.64–1.79×** | 1.68–1.81× |
| 6 | 6×8 (C: 8×8) | 76 / 81 / 80 | 79 / 81 / 84 | **115 / 118 / 117** | **1.40–1.45×** | 1.46–1.51× |
| 7 | 7×8 (C: 8×8) | 88 / 95 / 92 | 88 / 98 / 95 | **109 / 112 / 111** | 1.15–1.23× | 1.17–1.23× |
| 8 | 8×12 (C: 8×8) | 108 / 111 / 119 | 110 / 112 / 109 | **116 / 120 / 118** | 1.05–1.09× | 0.99–1.09× |

Other shapes (GFLOP/s, B / C / C2):
- 256³: 104 / 105 / 105. 512³: 108 / 110 / **115**. 1024³: 119 / 113 / 119. One run each; C's 113 at 1024³ is probably noise, so rerun before reading anything into it.
- 1024×3×1024 and 1024×6×1024 (narrow N): 15 / 14 / 16 and 28 / 29 / 31. All three configs are slow, because A (1024×1024, not constant) is packed on every call and dominates.
- 100×200×50: 64 / 63 / **58** (0.90×). This is a tiny matmul (31 µs), where 8×12 pads N from 200 to 204 and the short K = 50 gives little room. A case to watch: maybe small matmuls should keep 8×8.

Reading:
- **Exact narrow tiles pay off most at M = 5–6.** IREE pads these to 8 rows (up to 37% wasted FMAs), and its 8×8 tile has no K-split anyway. C2 gets 115–121 GFLOP/s at M = 5–6, about the same as the full 8×12 tile.
- **M = 7 is lower (about 110):** 7×8 has 14 accumulators, below the 16 needed to hide the FMA latency. It is probably not K-split, because doubling to 28 accumulators would leave too few registers under the generator's budget (`num_vecs − vecsPerStep − 2`). Not checked yet.
- **8×12 matches the tile-level gain** (1.06–1.10×) at M = 8 and 512³, ties at 256³ and 1024³, and loses on the tiny 100×200×50.

**x86, stages 1 and 2** (2026-11-27, sorgan).

How it is built (the same pattern as arm64):
- **Kernels:** `gen_iree_ukr.sh -I avx2` generates 1–8×8 and 6×16; `-I avx512` generates 1–16×16 and 12×32 (52 `.ll` files in `arch/x86_64/ukr/`). The lowering is target-independent, so they were generated on the Mac.
- **Wrapper and selector:** `arch/x86_64/mmt4d_x86_64_ukr.c`. AVX2 and AVX-512 share one bitcode, so `iree_uk_mmt4d_select_tile_func_x86_64_ukr` checks `iree_uk_cpu_x86_64_avx512_base` first, then `avx2_fma`. `mmt4d_x86_64_entry_point.c` calls it under `#ifdef IREE_UK_USE_UKR`; the CMake adds `ukernel_bitcode_x86_64_ukr.bc` as for arm64.
- **Stage 2 tile choice** (`chooseUkrMatmulTile`): AVX-512: n ≤ 16 → n×16, else 12×32 (n = 16 changed from 12×32 to the exact 16×16 on 2026-11-28, problem 1; not yet rebuilt or measured). AVX2+FMA: n ≤ 8 → n×8, else 6×16 (n = 8 changed from 6×16 to 8×8 on 2026-11-28, same reason; not yet rebuilt or measured). Narrow N is transposed as before.
- **Stage 1 tiles** are IREE's: AVX-512 1/2/4/8×16 for narrow M (M = 3 → 4×16, 5–8 → 8×16) and 16×16 otherwise; AVX2 1/2/4×8 for narrow M and 8×8 otherwise.

Verified:
- **Tile choice:** checked on the Mac by cross-compiling for cascadelake and skylake (`innerTileSizes` and the kernel referenced in each dispatch), e.g. M = 3: C 4×16 / 4×8, C2 3×16 / 3×8; M = 13: C2 13×16 (AVX-512), 6×16 (AVX2).
- **Kernel check** on the nodes (`llc -mcpu=native`): avx512 374/374 ok on cpu1, avx2 198/198 ok on cpu6.
- **End to end:** all 468 rows per node (39 shapes × 3 configs × 4 runs) are correct.

Results: `results/iree_e2e_x86/sorgan-cpu{1,6}/`, 1 thread pinned to CPU 0, f32, 10 reps. Prepack B: median of 3 runs (run-to-run spread ≤ 2%, except 13×4096×1024 at 4% and 512³ at 5% on cpu1). Arg B: one run. Values are speedups over B (IREE), for N×K = 1024×1024 / 4096×1024.

AVX-512, cpu1 (Xeon Gold 6252, Cascade Lake), prepack B:

| M | C tile → C2 tile | C / B | C2 / B | C2 / C |
|---|---|---|---|---|
| 1, 2, 4 | same | 0.98–1.00 | 0.98–1.00 | 1.00 |
| 3 | 4×16 → 3×16 | 0.98 / 0.99 | 1.02 / 1.03 | 1.04 |
| 5–7 | 8×16 → 5/6/7×16 | 1.00–1.01 | 1.02–1.09 | 1.01–1.08 |
| 8 | 8×16 | 1.01 | 1.01 | 1.00 |
| 9 | 16×16 → 9×16 | 1.19 / 1.22 | **1.48 / 1.54** | 1.25 / 1.27 |
| 12 | 16×16 → 12×16 | 1.19 / 1.16 | **1.36 / 1.40** | 1.14 / 1.21 |
| 15 | 16×16 → 15×16 | 1.19 / 1.14 | 1.24 / 1.27 | 1.04 / 1.12 |
| 16 | 16×16 → 12×32 | 1.19 / 1.15 | 0.92 / 0.94 | **0.78 / 0.81** |

(M = 10, 11, 13, 14 fall between their neighbours.)

AVX2, cpu6 (Xeon E-2224, Coffee Lake), prepack B:

| M | C tile → C2 tile | C / B | C2 / B | C2 / C |
|---|---|---|---|---|
| 1 | 1×8 | **1.47** / 1.12 | 1.47 / 1.12 | 1.00 |
| 2 | 2×8 | **1.34** / 1.05 | 1.35 / 1.06 | 1.00 |
| 3 | 4×8 → 3×8 | 0.98 / 0.99 | 1.27 / 1.09 | 1.30 / 1.10 |
| 4 | 4×8 | 0.97 / 1.00 | 0.98 / 1.00 | 1.00 |
| 5 | 8×8 → 5×8 | 1.01 / 1.02 | 1.06 / 1.05 | 1.05 / 1.03 |
| 6 | 8×8 → 6×8 | 1.02 / 1.03 | 0.93 / 0.94 | **0.91 / 0.92** |
| 7 | 8×8 → 7×8 | 1.01 / 1.02 | 1.12 / 1.08 | 1.12 / 1.06 |
| 8 | 8×8 → 6×16 | 1.02 / 1.02 | 0.84 / 0.86 | **0.82 / 0.84** |
| 9–12 | 8×8 → 6×16 | 1.01–1.03 | **1.62–1.71 / 1.42–1.44** | 1.39–1.70 |
| 13–16 | 8×8 → 6×16 | 1.01–1.08 | 1.09–1.20 | 1.07–1.13 |

Other shapes, C / B and C2 / B (prepack; arg B in brackets):

| Shape | AVX-512 C | AVX-512 C2 | AVX2 C | AVX2 C2 |
|---|---|---|---|---|
| 256³ | 1.18 (1.15) | **0.81** (1.27) | 1.06 (1.15) | 1.00 (1.13) |
| 512³ | 1.24 (1.16) | **0.97** (1.28) | 1.03 (1.13) | **0.83** (1.19) |
| 1024³ | 1.19 (1.14) | 1.25 (**1.41**) | 1.02 (1.02) | 1.12 (**1.36**) |
| 100×200×50 | 1.05 | 1.06 | 1.11 | 1.09 |
| 1024×{3,6,13}×1024 | 0.98–1.04 | 1.01–1.06 | 0.99–1.02 | 0.99–1.02 |

Reading:
- **Small M on x86 is bound by streaming B, not by the kernel.** At M ≤ 8 on cpu1 all three configs take the same time: 1×1024×1024 runs at 11.6 GFLOP/s, i.e. the 4 MB packed B streams at about 23 GB/s, which does not fit in the 1 MB L2. On cpu6 the 1024×1024 B (4 MB) fits in the 8 MB L3, and the ukr K-split shows (1.47× at M = 1, 1.34× at M = 2). With 4096×1024 (16 MB, not in L3) the gain drops to 1.12× / 1.05×. On the M4 the same B stayed in its large L2, so the tile-level gains carried through.
- **Stage 1 on AVX-512 wins 1.14–1.24×** wherever the 16×16 tile is used (M = 9–16, 256³–1024³): the ukr 16×16 is better than IREE's. On AVX2 the 8×8 tile ties.
- **Exact narrow tiles help when IREE pads a lot:** M = 9 on AVX-512 (IREE pads to 16) gains 1.25× over C and 1.5× over IREE; M = 3 on AVX2 gains 1.10–1.30×. AVX2 M = 9–12 gains 1.4–1.7×, because 6×16 pads 9–12 to 12 while IREE's 8×8 pads them to 16 and is also the weaker tile.
- **Problem 1, padding from the large tile:** M = 16 on AVX-512 gets 12×32, so M is padded to 24 (1.5× the work), and loses 19–22% against C's 16×16. AVX2 M = 8 gets 6×16, padded to 12, and loses 16–18% against 8×8. The rule "n ≤ maxNarrow → narrow tile, else large tile" should compare padding: at M = 16 (AVX-512) and M = 8 (AVX2) the exact 16×16 / 8×8 tiles exist and do no padding.
- **Problem 2, AVX2 6×8 at M = 6 is 8–9% slower than C's 8×8**, although 8×8 pads 2 rows. Not explained yet; check the 6×8 kernel's K-split (6 accumulators of 8 floats) at tile level.
- **Problem 3, the large tiles seemed to lose on mid-size square matmuls with prepacked B** (AVX-512 12×32 at 256³ was 0.69× of C prepacked but 1.10× with arg B; AVX2 6×16 at 512³ 0.80× vs 1.06×). **Solved, 2026-11-27: a measurement artifact of the allocator, not the kernel or the compiled code.**
  - The compiled code is the same in both modes: the mm dispatch differs only in its bindings (B in its own constant buffer instead of sharing the transient with A), and the host program runs the same pack-A + mm dispatches per call for C and C2.
  - In prepack mode each call took about 96 page faults (`perf stat`, 256³, cpu1), about 0.12 ms. glibc returned the per-call buffers to the OS (trim / mmap threshold) and every call faulted them back in. Whether it happens depends on allocation sizes and order; in the sweep it hit C2 (transient 270336 bytes) but not C (262144); in a later probe it hit B, C and C2 alike. Arg mode had no faults.
  - With `GLIBC_TUNABLES=glibc.malloc.trim_threshold=…:glibc.malloc.mmap_threshold=…` or with IREE's `--device_allocator=caching`, the faults are gone. 256³, cpu1, ms (B / C / C2): prepack default 0.419 / 0.374 / 0.360, prepack caching **0.284 / 0.238 / 0.222**, arg caching 0.305 / 0.261 / 0.236. C2 is then 1.28× over B, as with arg B.
  - The M4 is not affected (macOS malloc): prepack 256³ 0.309 vs 0.307 ms with and without the caching allocator.
  - Fix: `iree_bench.py` uses the caching allocator by default. The x86 tables above are from the default allocator; see the rerun below.
  - Side note: when compiling IREE's dumped dispatch benchmarks (`--iree-hal-dump-executable-benchmarks-to`), pass the same ukr flags. Without them C2's 12×32 tile has no ukr tile function and falls back to IREE's generic tile (17 ms instead of 0.17 ms at 256³).
- At 1024³ the large tiles win clearly: 1.25× (AVX-512) and 1.12× (AVX2) prepacked, 1.41× and 1.36× with arg B.

**Rerun with the caching allocator, all three architectures** (2026-11-27). Same 39 shapes (`test/iree_shapes/x86.csv`) on the M4, cpu1 and cpu6, B, C and C2, 1 thread, 10 reps: B as a module constant (3 runs, median), B as an argument (1 run) and B packed offline by the parameter encoder (1 run). All 585 rows per machine are correct; kernel checks 374/374 (AVX-512) and 198/198 (AVX2). CSVs in `results/iree_e2e/m4/` and `results/iree_e2e_x86/sorgan-cpu{1,6}/` (this replaces the default-allocator x86 CSVs; those are in git history). Plots: `results/plots/iree_e2e_{prepackb,argb,paramb}.png` (`scripts/plot_iree_e2e.py --mode prepack|arg|param`). Largest run-to-run spread of a row over the 3 constant-B runs: 11% (M4, B at M = 1, a 0.11 ms call); most rows under 2%.

Speedup over B (IREE), B prepacked as a constant, C / C2:

| shape | M4 | AVX-512 | AVX2 |
|---|---|---|---|
| 1×1024×1024 | 2.76 / 2.76 | 0.99 / 0.99 | 1.47 / 1.46 |
| 2×1024×1024 | 2.58 / 2.58 | 0.99 / 0.99 | 1.35 / 1.35 |
| 3×1024×1024 | 1.72 / **2.05** | 0.99 / 1.03 | 0.98 / **1.28** |
| 5×1024×1024 | 1.01 / **1.81** | 1.01 / 1.08 | 1.01 / 1.05 |
| 6×1024×1024 | 1.04 / **1.51** | 1.01 / 1.04 | 1.03 / 0.93 |
| 8×1024×1024 | 1.02 / 1.08 | 1.01 / 1.00 | 1.02 / 0.84 |
| 9×1024×1024 | 1.01 / 1.08 | 1.19 / **1.49** | 1.01 / **1.63** |
| 12×1024×1024 | 1.01 / 1.07 | 1.18 / **1.35** | 1.01 / **1.72** |
| 16×1024×1024 | 1.01 / 1.08 | 1.19 / 0.92 | 1.02 / 1.10 |
| 1×4096×1024 | 2.67 / 2.65 | 1.00 / 0.99 | 1.12 / 1.12 |
| 9×4096×1024 | 1.01 / 1.09 | 1.21 / **1.55** | 1.02 / **1.48** |
| 100×200×50 | 0.98 / 0.89 | 1.06 / 1.07 | 1.13 / 1.10 |
| 256³ | 1.01 / 1.01 | 1.20 / **1.29** | 1.06 / 0.99 |
| 512³ | 1.02 / 1.07 | 1.25 / 1.24 | 1.03 / 1.05 |
| 1024³ | 0.95 / 0.99 | 1.20 / **1.38** | 1.02 / **1.24** |

Reading:
- **Problem 3 is gone:** AVX-512 256³ / 512³ / 1024³ are now 1.29 / 1.24 / 1.38× (C2) instead of 0.81 / 0.97 / 1.25×, AVX2 512³ 1.05× instead of 0.83×.
- **Problems 1 and 2 remain** (AVX-512 M = 16: 0.92×; AVX2 M = 8: 0.84×, M = 6: 0.93×), as expected: they are tile-choice issues.
- **Parameter encoder vs constant:** the same within a few percent on almost every row (e.g. AVX-512 C2 at 256³ 1.32 vs 1.29×, 1024³ 1.42 vs 1.38×). One exception: AVX2 256³ / 512³ / 1024³, where the param mode gives C2 1.18 / 1.19 / 1.32× against 0.99 / 1.05 / 1.24× with the constant. The C2 time barely changes; B (IREE) is slower in param mode (256³: 0.385 vs 0.336 ms). The constant-mode times are stable over the 3 runs (B / C / C2 0.336 / 0.317 / 0.339 ms), so this is not noise. Probably sensitivity to where the packed B buffer sits: the E-2224 has 256 KB of L2 per core, less than the 256³ working set. Not verified.
- **B as an argument:** the large tiles still win at 1024³ (AVX-512 1.41×, AVX2 1.36×). On the M4, C2 is 6–13% slower than C at M = 8–16 (8×12 vs 8×8 tile); this is probably the cost of packing B into the 12-wide layout on every call. Not verified.

Remaining stage 2 steps:
1. **x86 fixes:** problem 1 and the large-tile losses are solved (see "Model shapes and the tile fixes" below); problem 2 (AVX2 6×8) is not investigated. Problem 3 is solved (allocator).
2. **Repeated runs** (5 runs, as for the tile level) of the stage 2 sweep, plus the square sweep and the ResNet50 IM2ROW shapes, and the arg-B mode for the share of pack time.
3. **Small matmuls:** decide whether 8×12 should only be used above some size (100×200×50 lost 10%).
4. **Pack share:** measure the pack/unpack share with Tracy (`scripts/build_iree.sh -T`) for the new shapes, especially 3/5/6/7-row A packs and 12-wide B packs in arg-B mode.

**Model shapes and the tile fixes** (2026-11-30). Model shape files: `test/iree_shapes/{resnet50,qwen2_1.5b,qwen2.5_0.5b}.csv` (ResNet50 im2col batch 1, 20 layers; Qwen M = 1..16384 powers of 2, where the vocab projection M×151936×896 is about 93% of the work). All runs: B packed offline (`--prepack-b param`), f32, 1 thread, 1 run. CSVs `<model>_paramb_run_1.csv` (B, C, C2 before the fixes) and `<model>_paramb_c2fix_run_1.csv` (C2 after the fixes) in `results/iree_e2e/m4/` and `results/iree_e2e_x86/sorgan-cpu{1,6}/`. Plots `results/plots/iree_models_<model>.png` (`scripts/plot_iree_models.py --model <m>`; the old C2 is drawn gray). 16384×151936×896 is skipped for memory on the M4 and cpu6.

- **M4 fix.** IREE calls the smaller of M and N "narrow" even when it is large, and then runs the mmt4d transposed. The 8×12 tile was swapped too, so A (the activations) was packed into 12-row tiles on every call. IREE's codegen pack for 12 rows is 5–6× slower than for 8 (512×256×1536: 206 → 1311 µs). Fix in `chooseUkrMatmulTile` (arm64): a 12×8 NEON kernel, no swap of the full tile, and 8×8 when N pads more than 5% to a multiple of 12 or when K < 128. Result: ResNet50 0.98–1.09× of B (was 0.52–0.93 on large-M layers), Qwen M ≥ 8 1.06–1.11×, M = 1–4 1.7–2.7× (K-split).
- **Problem 1 solved:** AVX-512 n = 16 and AVX2 n = 8 keep the exact 16×16 / 8×8 tiles (AVX-512 M = 16: 0.92 → 1.19× of B; AVX2 M = 8: 0.84 → 1.02×).
- **x86: column-major full tiles.** The old C2 tiles (12×32 AVX-512, 6×16 AVX2) mostly lost to C on the model shapes. New kernels 32×12 (AVX-512) and 16×6 (AVX2): vectors along M, broadcasts from the RHS, the same loads/FMA ratio. The generator writes IREE's row-major output tile element by element (`ukernel_c_strided`, `UKR_LAYOUT=col`, shape suffix `c` in `gen_iree_ukr.sh`). The full tile swaps, so the long side always lands on the smaller of M and N.
- **Why 12×32 lost to 32×12 (tile level).** `iree_uk_mmt4d_using_tile_func` (`runtime/src/iree/builtins/ukernel/mmt4d.c:55`) re-reads every RHS panel once per row of LHS panels, i.e. ceil(M/M0) passes over B. With the same loop (`test/iree_tile_bench.c`, `--shapes`), AVX-512, K = 1536, GFLOP/s (`results/iree_tile_x86/c2tiles_sorgan-cpu1/`):

  | case | 12×32 | 32×12 | ukr 16×16 |
  |---|---:|---:|---:|
  | hot (1 tile, L1) | 213.6 | 210.6 | 160.2 |
  | warm 8×8 tiles | 137.8 | 191.3 | 150.1 |
  | cold | 112.4 | 153.2 | 113.1 |
  | whole 32×1536×1536 | 122.3 | 196.4 | 142.8 |
  | whole 32×8960×1536 | 66.3 | 151.9 | 97.6 |

  Same kernel speed in L1; the 32-wide RHS panels (196 KB at K = 1536) stop fitting in L2 in the inner loop. Caveat: in a compiled dispatch the order also depends on IREE's workgroup distribution (C at 32×8960 uses distribution [2, 1] and streams B once), so this is shown cleanly only at tile level. The column-major epilogue costs at short K: at K = 64, 32×12 runs at 144 vs 202 GFLOP/s for 12×32 (hot).
- **Spills when IREE inlines the kernel.** IREE marks all ukernel bitcode `alwaysinline` (`compiler/plugins/target/LLVMCPU/builtins/UKernel.cpp`). Inlined into a dispatch that also has a partial-tile path (32×8960×1536: 8960 % 12 ≠ 0; 1024×896×4864), the 32×12 K loop had 92–94 stack loads/stores per 96 FMAs. The same `.ll` compiled standalone has none; the optimized IR still keeps the accumulators in registers, so it is the backend's register allocation. Fix: the fork skips `alwaysinline` for functions marked `noinline`, and `gen_iree_ukr.sh` marks the four stage-2 full tiles (32×12, 12×32, 16×6, 6×16) `noinline`. C's kernels stay inlined, so C is unchanged. After the fix no surveyed dispatch spills. The link to the partial tile is a correlation from two spilling shapes and one clean one; the mechanism was not traced further.
- **Tile rules now (x86, `chooseUkrMatmulTile`):** short-K fallback to 16×16 / 8×8 for K < 256 (was 128); AVX2 picks among 16×6, its swap and 8×8 by padded volume (the swap must pad 1% less, 8×8 5% less), and uses 8×8 when the mmt4d is transposed with the 6 side on M and min(M, N) < 256 (IREE's 6-row pack of A is 3–4× slower than the 8-row one); AVX-512 keeps the padding fallbacks of the first version.
- **Subset check** (`test/iree_shapes/x86_check.csv`, 17 shapes, 2 runs, `results/iree_e2e_x86/x86check2_sorgan-cpu{1,6}/`, table `tmp/c2probe/check2.py`): no shape below C (lowest C2/C 0.99). Before the spill fix: AVX-512 32×8960×1536 1.00× of B and 1024×896×4864 0.89×; after: 1.45× and 1.50×. AVX-512 large M (16384×1536×1536, 2048×8960×1536) 1.68–1.77× (was 1.13–1.22×).

Whole-model speedup over B (sum of the shape times), new C2 / C in brackets:

| model | node | C | old C2 | **new C2** | min C2/C over shapes |
|---|---|---:|---:|---:|---:|
| ResNet50 | AVX-512 (cpu1) | 1.19 | 1.10 | **1.25** (1.05) | 0.96 |
| ResNet50 | AVX2 (cpu6) | 1.05 | **1.21** | 1.15 (1.09) | 0.97 |
| Qwen2-1.5B | AVX-512 | 1.12 | 0.92 | **1.42** (1.27) | 0.92 |
| Qwen2-1.5B | AVX2 | 1.04 | 1.04 | **1.39** (1.34) | 0.99 |
| Qwen2.5-0.5B | AVX-512 | 1.17 | 0.96 | **1.47** (1.26) | 0.98 |
| Qwen2.5-0.5B | AVX2 (no M = 16384 vocab) | 1.04 | 0.93 | **1.39** (1.34) | 0.99 |

Caveats:
- **AVX2 ResNet50 is worse than the old 6×16 tile** (1.15 vs 1.21× whole model). The loss is on the transposed small-N layers: 784×128×1152 1.05 vs 1.31×, 3136×64×576 1.00 vs 1.14×, 784×128×512 1.05 vs 1.24×. The new rule sends them to 8×8; the old C2 put 16 rows on M (A packed 16 rows, mmt4d 6×16). Likely fix, not tested: when transposed and min(M, N) < 256, try that orientation (N = 64 → 66, 128 → 132, about 3% padding) before 8×8.
- **AVX-512: 12 rows on a small M would pad less.** The old 12×32 is still better on 49×2048×512 (1.63 vs 1.48× of B), 49×2048×1024 (1.70 vs 1.58×) and 196×1024×256 (1.46 vs 1.23×). A least-padding choice among 12×32, 32×12 and 16×16, as on AVX2, is left for later. AVX-512 ResNet layers with N < M (3136×64×576, 784×128×1152) gain only 1.02–1.05× over C: the 12-row pack of A takes most of the mmt4d gain (pack 1.26–1.46× slower than the 16-row one in the dispatch probe).
- **Qwen2-1.5B on cpu1, M ≤ 16 with the 8960×1536 / 1536×8960 weights: 0.92–0.97 of C.** At these M, C2 uses the same n×16 kernel as C, so this is not the tile choice; most likely run-to-run variation in a memory-bound case (C and C2 come from different jobs, 1 run each). The same M on Qwen2.5 and on cpu6 is 0.98–1.00. Not verified with repeated runs.
- All model results are 1 run. The short-K fallback means 12544×64×147 and 3136×256×64 equal C by design; at K = 147 the column-major tiles have no kernel-level gain either.

**After stage 2: evaluate prefetching in the micro-kernels.**
- **Today neither side prefetches inside the tile function.** IREE's tile functions have no prefetches. The only ones are three hints per row of tiles in the shared outer loop, `iree_uk_mmt4d_using_tile_func` (`runtime/src/iree/builtins/ukernel/mmt4d.c:87-91`): output row to L3, then the LHS panel and the first RHS panel to L1. Both configs B and C use this same loop, so the comparison is fair. The ukr generator has K-loop prefetch code, but it is commented out (`lib/Ukernel.cpp:196`, `:250-254`).
- **Where it could help:** the cases that are not FMA-bound.
  - Narrow tiles at large K, which become L1/L2-bandwidth bound (section 3; for example 1×16 at K = 1024).
  - Cold mode.
  - Wide RHS panels from the stage 2 shapes.
- **How to test:**
  1. Re-enable the generator's prefetch with a lookahead parameter.
  2. Compare with and without it, first at tile level (`scripts/iree_tile_bench.sh`, hot/warm/cold), then in IREE (`iree_bench.py --prepack-b`).
  3. Keep it only where it measurably helps. IREE's `common.h` asks for explicit prefetches to be justified by measurements on a specific CPU.

### B. Upstream route
- Target the new `inner_tiled` LLVM-ukernel framework (`#iree_cpu.ukernel_provider`, `--iree-llvmcpu-enable-llvm-ukernels=inner_tiled`, PRs #24567–24569, tracking issue #24574). Its pointer-plus-offset ABI maps closely onto `--entry=bare`.
- Pitch: MLIR-generated bitcode for shapes IREE does not hand-write (larger x86 and arm64 tiles, RVV, SME), with a machine-model-driven K-split. Use the three-ISA tile results as evidence, and the end-to-end numbers once Config C exists.
- Caveat for the pitch: the K-split changes the order of FP summation along K. Results are not bitwise identical to IREE, but they stay within tolerance.
- Open a discussion with maintainers (Benoit Jacob) before writing a large PR.

### C. Research angles
- **SME:** IREE has no usable f32 SME GEMM on M4 (see `plan.md`, 1.4–2.7 GFLOP/s). The SME kernel must own the M1×N1 loop, because streaming-mode entry per tile is too expensive.
- **RVV:** riscv64 uses codegen unless `+xsmtvdot` is enabled, so there is room for generated kernels (for example 16×13).
- **Strides:** skip the LHS pack and output unpack while weights stay packed.
- Add IREE as an MLIR-compiler baseline in the GAMM paper.

### Caveats
- K-split changes the FP summation order along K (see 5.B).
- Default BLIS kernels can now get a K-split too (for example, the haswell 6×8 gets 2 sets). Check that the paper numbers still reproduce, or pass `--k-split=1`.
- These are tile-level results only. IREE picks the tile from the matmul's static M (or N) rounded up to a power of two, and pads the rest:
  - arm64 and AVX2: M = 1 → 1×8, M = 2 → 2×8, M = 3–4 → 4×8, M ≥ 5 or dynamic → 8×8.
  - AVX-512: the same idea, up to 8×16 for M = 5–8, and 16×16 above that.
  - The end-to-end gain therefore depends on the shape mix (small-M, GEMV-like, decode-style) and on pack/padding costs for new shapes.
