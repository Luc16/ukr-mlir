"""Level-2 IREE baseline: compile linalg.matmul with several IREE CPU configs,
check results against numpy and report GFLOP/s (see plan.md, "Level 2").

Configs:
  A  data tiling + codegen (ukernels off)
  B  data tiling + IREE mmt4d ukernels
  C  data tiling + ukr-mlir tile functions inside IREE's mmt4d ukernel, IREE's
     tile shapes (stage 1; needs iree-compile from the fork in external/iree,
     see SUMMARY.md 4.4)
  C2 C + ukr-mlir tile shapes in the encoding (stage 2: exact narrow tiles,
     8x12 on arm64)
  D  Arm SME codegen (no data tiling, scalable vectorization, +sme)

Usage:
  python3 scripts/iree_bench.py --iree-bin /path/to/venv/bin -c A,B,D -s 256,512,1024
  python3 scripts/iree_bench.py --iree-bin external/iree-build/tools -c B,C -s 256,512
  python3 scripts/iree_bench.py --iree-bin external/iree-build/tools -c B,C --prepack-b \
      --shapes-file test/iree_shapes/small_m.csv

--prepack-b writes B into the module as a constant, the way model weights are:
IREE hoists its pack into an initializer that runs once at module load, and @mm
takes only A (CSV column b = prepack).
--prepack-b param goes one step further, the way IREE deploys weights: the
compile also writes a parameter encoder module (--iree-parameter-encoder-output-file),
iree-encode-parameters runs it offline to write the packed B to an .irpa, and
the main module only loads that (--parameters=encoded=...). No pack of B runs
in the benchmarked process at all (b = param). The per-call work is the same
as with the constant: pack A, then mmt4d + unpack.

iree-run-module / iree-benchmark-module use IREE's caching device allocator
(--device-allocator, default caching). With the default allocator, glibc can
return the per-call buffers to the OS, and every call then page-faults them
back (about 96 faults, 0.12 ms per call at 256^3 on sorgan-cpu1), depending
on allocation sizes; this was "problem 3" in SUMMARY.md 5.A.
  python3 scripts/iree_bench.py --shapes-file shapes.csv -o results/iree.csv
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys

import numpy as np

TARGET = [
    "--iree-hal-target-device=local",
    "--iree-hal-local-target-device-backends=llvm-cpu",
]

CONFIGS = {
    "A": TARGET + [
        "--iree-llvmcpu-target-cpu=host",
        "--iree-opt-data-tiling",
        "--iree-llvmcpu-enable-ukernels=none",
    ],
    "B": TARGET + [
        "--iree-llvmcpu-target-cpu=host",
        "--iree-opt-data-tiling",
        "--iree-llvmcpu-enable-ukernels=mmt4d",
    ],
    "C": TARGET + [
        "--iree-llvmcpu-target-cpu=host",
        "--iree-opt-data-tiling",
        "--iree-llvmcpu-enable-ukernels=mmt4d",
        "--iree-llvmcpu-ukr-tiles",
    ],
    "C2": TARGET + [
        "--iree-llvmcpu-target-cpu=host",
        "--iree-opt-data-tiling",
        "--iree-llvmcpu-enable-ukernels=mmt4d",
        "--iree-llvmcpu-ukr-tile-shapes",
    ],
    # 'host' cannot be combined with explicit features, so name the CPU.
    # Without --iree-llvmcpu-enable-scalable-vectorization IREE emits NEON.
    # vscale-range=4,4 matches the M4's 512-bit SVL.
    "D": TARGET + [
        "--iree-llvmcpu-target-cpu=apple-m4",
        "--iree-llvmcpu-target-cpu-features=+sme,+sme2",
        "--iree-llvmcpu-enable-scalable-vectorization",
        "--iree-llvmcpu-vscale-range=4,4",
        "--iree-opt-data-tiling=false",
    ],
}

MLIR_TYPES = {"f32": np.float32, "f16": np.float16}


def matmul_mlir(m, n, k, dtype, b=None):
    """linalg.matmul as @mm. With `b` (a numpy array), B is a constant in the
    module instead of an argument, so IREE prepacks it at compile time."""
    if b is None:
        args = f"%a: tensor<{m}x{k}x{dtype}>, %b: tensor<{k}x{n}x{dtype}>"
        b_const = ""
    else:
        args = f"%a: tensor<{m}x{k}x{dtype}>"
        b_const = (f'  %b = arith.constant dense<"0x{b.astype(b.dtype.newbyteorder("<")).tobytes().hex().upper()}"> '
                   f": tensor<{k}x{n}x{dtype}>\n")
    return f"""
func.func @mm({args}) -> tensor<{m}x{n}x{dtype}> {{
{b_const}  %z = arith.constant 0.0 : {dtype}
  %e = tensor.empty() : tensor<{m}x{n}x{dtype}>
  %c = linalg.fill ins(%z : {dtype}) outs(%e : tensor<{m}x{n}x{dtype}>) -> tensor<{m}x{n}x{dtype}>
  %r = linalg.matmul ins(%a, %b : tensor<{m}x{k}x{dtype}>, tensor<{k}x{n}x{dtype}>)
                     outs(%c : tensor<{m}x{n}x{dtype}>) -> tensor<{m}x{n}x{dtype}>
  return %r : tensor<{m}x{n}x{dtype}>
}}
"""


def tool(bin_dir, name):
    path = os.path.join(bin_dir, name) if bin_dir else shutil.which(name)
    if not path or not os.path.exists(path):
        sys.exit(f"error: {name} not found (pass --iree-bin or put it on PATH)")
    return path


def run(cmd, timeout, cpu=None):
    """Run cmd; with `cpu` (Linux only), pin it to that CPU."""
    pin = (lambda: os.sched_setaffinity(0, {cpu})) if cpu is not None else None
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, preexec_fn=pin)


def device_flags(threads, allocator="caching"):
    alloc = [f"--device_allocator={allocator}"] if allocator else []
    if threads == 1:
        return ["--device=local-sync", *alloc]
    return ["--device=local-task", f"--task_topology_max_group_count={threads}", *alloc]


def parse_shapes(args):
    shapes = []
    if args.shapes_file:
        with open(args.shapes_file) as f:
            for row in csv.reader(f):
                if not row or row[0].strip().startswith("#"):
                    continue
                shapes.append(tuple(int(x) for x in row[:3]))
    for s in args.square:
        shapes.append((s, s, s))
    return shapes


def bench_one(args, cfg, m, n, k, workdir):
    suffix = {None: "", "const": "_prepackb", "param": "_paramb"}[args.prepack_b]
    tag = f"{cfg}_{m}x{n}x{k}_{args.dtype}{suffix}"
    src = os.path.join(workdir, f"mm_{m}x{n}x{k}_{args.dtype}{suffix}.mlir")
    vmfb = os.path.join(workdir, f"{tag}.vmfb")

    rng = np.random.default_rng(0)
    np_t = MLIR_TYPES[args.dtype]
    a = rng.uniform(-1, 1, (m, k)).astype(np_t)
    b = rng.uniform(-1, 1, (k, n)).astype(np_t)
    with open(src, "w") as f:
        f.write(matmul_mlir(m, n, k, args.dtype, b if args.prepack_b else None))

    params = []
    if args.prepack_b == "param":
        enc_mlir, enc_vmfb = os.path.join(workdir, f"enc_{tag}.mlir"), os.path.join(workdir, f"enc_{tag}.vmfb")
        irpa = os.path.join(workdir, f"packed_{tag}.irpa")
        for f in (enc_mlir, irpa):
            if os.path.exists(f):
                os.remove(f)
        encoder = [f"--iree-parameter-encoder-output-file={enc_mlir}"]
    else:
        encoder = []

    r = run([tool(args.iree_bin, "iree-compile"), src, *CONFIGS[cfg], *encoder, "-o", vmfb], args.timeout)
    if r.returncode != 0:
        return {"status": "compile_error", "detail": r.stderr.strip().splitlines()[-1:]}
    # Without an encoding (config D) there is nothing to encode, no encoder is
    # written and B stays a constant in the main module.
    if encoder and os.path.exists(enc_mlir):
        r = run([tool(args.iree_bin, "iree-compile"), enc_mlir, *CONFIGS[cfg], "-o", enc_vmfb], args.timeout)
        if r.returncode != 0:
            return {"status": "encoder_compile_error", "detail": r.stderr.strip().splitlines()[-1:]}
        r = run([tool(args.iree_bin, "iree-encode-parameters"), f"--module={enc_vmfb}",
                 f"--output=encoded={irpa}", "--quiet"], args.timeout)
        if r.returncode != 0:
            return {"status": "encode_error", "detail": r.stderr.strip().splitlines()[-1:]}
        params = [f"--parameters=encoded={irpa}"]

    a_npy, b_npy = os.path.join(workdir, f"a_{tag}.npy"), os.path.join(workdir, f"b_{tag}.npy")
    out_npy = os.path.join(workdir, f"out_{tag}.npy")
    np.save(a_npy, a)
    inputs = [f"--input=@{a_npy}"]
    if not args.prepack_b:
        np.save(b_npy, b)
        inputs.append(f"--input=@{b_npy}")
    common = [f"--module={vmfb}", "--function=mm", *device_flags(args.threads, args.device_allocator),
              *params, *inputs]

    r = run([tool(args.iree_bin, "iree-run-module"), *common, f"--output=@{out_npy}"], args.timeout, args.pin_cpu)
    if r.returncode != 0:
        return {"status": "run_error", "detail": r.stderr.strip().splitlines()[-1:]}
    ref = a.astype(np.float64) @ b.astype(np.float64)
    out = np.load(out_npy).astype(np.float64)
    max_err = float(np.max(np.abs(out - ref)) / max(1.0, float(np.max(np.abs(ref)))))
    tol = 1e-4 if args.dtype == "f32" else 1e-2

    r = run([tool(args.iree_bin, "iree-benchmark-module"), *common,
             f"--benchmark_repetitions={args.reps}",
             "--benchmark_report_aggregates_only=true",
             "--benchmark_format=json"], args.timeout, args.pin_cpu)
    if r.returncode != 0:
        return {"status": "bench_error", "detail": r.stderr.strip().splitlines()[-1:]}
    report = json.loads(r.stdout[r.stdout.index("{"):])
    median = next(b for b in report["benchmarks"] if b.get("aggregate_name") == "median")
    secs = median["real_time"] * {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0}[median["time_unit"]]

    return {
        "status": "ok" if max_err <= tol else "WRONG",
        "max_rel_err": max_err,
        "median_ms": secs * 1e3,
        "gflops": 2.0 * m * n * k / secs / 1e9,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--iree-bin", default=os.environ.get("IREE_BIN", ""),
                   help="directory with iree-compile & co (default: $IREE_BIN or PATH)")
    p.add_argument("-c", "--configs", default="A,B,D", help="comma-separated subset of A,B,C,C2,D")
    p.add_argument("-s", "--square", default="", help="comma-separated square sizes, e.g. 256,512,1024")
    p.add_argument("--shapes-file", help="CSV with M,N,K per line ('#' comments allowed)")
    p.add_argument("-p", "--dtype", default="f32", choices=sorted(MLIR_TYPES))
    p.add_argument("--prepack-b", nargs="?", const="const", choices=["const", "param"],
                   help="B prepacked like model weights: 'const' (the default when given without a "
                        "value) makes B a module constant packed by an initializer at load; 'param' "
                        "packs it offline with IREE's parameter encoder (see above)")
    p.add_argument("--device-allocator", default="caching",
                   help="--device_allocator for iree-run-module / iree-benchmark-module "
                        "(default caching; '' for IREE's default)")
    p.add_argument("-t", "--threads", type=int, default=1)
    p.add_argument("-r", "--reps", type=int, default=20, help="benchmark repetitions (median reported)")
    p.add_argument("-w", "--workdir", default="tmp/iree")
    p.add_argument("-o", "--output", help="CSV file for results")
    p.add_argument("--timeout", type=int, default=600, help="per-command timeout in seconds")
    p.add_argument("--pin-cpu", type=int, default=None,
                   help="pin iree-run-module / iree-benchmark-module to this CPU (Linux); "
                        "iree-compile stays unpinned")
    args = p.parse_args()
    args.square = [int(x) for x in args.square.split(",") if x]

    shapes = parse_shapes(args)
    if not shapes:
        args.square = [256, 512, 1024]
        shapes = parse_shapes(args)
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    for c in configs:
        if c not in CONFIGS:
            sys.exit(f"error: unknown config {c!r} (available: {', '.join(CONFIGS)})")
    os.makedirs(args.workdir, exist_ok=True)

    fields = ["config", "M", "N", "K", "dtype", "b", "threads", "status", "median_ms", "gflops",
              "max_rel_err"]
    b_mode = {None: "arg", "const": "prepack", "param": "param"}[args.prepack_b]
    rows = []
    print(f"{'cfg':<4}{'M':>6}{'N':>6}{'K':>6}  {'b':<8}{'status':<14}{'ms':>10}{'GFLOP/s':>10}")
    for (m, n, k) in shapes:
        for cfg in configs:
            try:
                res = bench_one(args, cfg, m, n, k, args.workdir)
            except subprocess.TimeoutExpired:
                res = {"status": "timeout"}
            row = {"config": cfg, "M": m, "N": n, "K": k, "dtype": args.dtype, "b": b_mode,
                   "threads": args.threads, **res}
            rows.append(row)
            ms = f"{res['median_ms']:.3f}" if "median_ms" in res else "-"
            gf = f"{res['gflops']:.1f}" if "gflops" in res else "-"
            print(f"{cfg:<4}{m:>6}{n:>6}{k:>6}  {b_mode:<8}{res['status']:<14}{ms:>10}{gf:>10}"
                  + (f"  {res['detail']}" if "detail" in res else ""), flush=True)

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"results written to {args.output}")


if __name__ == "__main__":
    main()
