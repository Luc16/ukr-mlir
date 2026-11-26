"""Run one matmul through IREE and show the raw tool output.

For a single M x N x K this writes the same .mlir as iree_bench.py, then for each
config prints every command it runs together with the unmodified output of
iree-compile, iree-run-module and iree-benchmark-module, followed by a short
summary (correctness against numpy, median time, GFLOP/s).

Usage:
  .venv/bin/python scripts/iree_run_one.py -m 1 -n 1024 -k 1024
  .venv/bin/python scripts/iree_run_one.py -m 4 -n 4096 -k 1024 --prepack-b
  .venv/bin/python scripts/iree_run_one.py -m 8 -n 1024 -k 1024 -c C --dump

--dump also writes IREE's per-dispatch files (MLIR, linked LLVM IR, assembly)
to <workdir>/dump_<config>/ and lists the dispatches and the ukernel tile
functions that ended up in the code.
"""

import argparse
import glob
import json
import os
import re
import shlex
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iree_bench import CONFIGS, MLIR_TYPES, device_flags, matmul_mlir, tool  # noqa: E402


def section(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}", flush=True)


def run_show(cmd, timeout):
    """Print the command, run it and print its output (stdout + stderr, in order) verbatim."""
    print(f"$ {shlex.join(cmd)}\n", flush=True)
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if r.stdout:
        print(r.stdout, end="" if r.stdout.endswith("\n") else "\n")
    print(f"[exit code {r.returncode}]", flush=True)
    return r


def show_dump(dump_dir):
    """List the dispatches and count the FMAs in the final assembly. The ukernel
    is inlined into the mmt4d dispatch, so its function names do not survive."""
    print(f"\nDump in {dump_dir}:")
    for f in sorted(os.listdir(dump_dir)):
        print(f"  {f}")
    dispatches = sorted(f[len("module_"):-len(".mlir")] for f in os.listdir(dump_dir)
                        if f.startswith("module_") and f.endswith(".mlir") and "_benchmark" not in f)
    print(f"\nDispatches: {', '.join(dispatches)}")
    for s in sorted(glob.glob(os.path.join(dump_dir, "*.s"))):
        text = open(s).read()
        fmla = len(re.findall(r"\bfmla\b", text))
        print(f"{os.path.basename(s)}: {fmla} fmla instructions")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-m", type=int, required=True)
    p.add_argument("-n", type=int, required=True)
    p.add_argument("-k", type=int, required=True)
    p.add_argument("--prepack-b", action="store_true",
                   help="make B a constant (like model weights) so IREE packs it at compile time")
    p.add_argument("-c", "--configs", default="B,C", help="comma-separated subset of A,B,C,C2,D")
    p.add_argument("--iree-bin", default=os.environ.get("IREE_BIN", "external/iree-build/tools"),
                   help="directory with iree-compile & co (default: $IREE_BIN or external/iree-build/tools)")
    p.add_argument("-p", "--dtype", default="f32", choices=sorted(MLIR_TYPES))
    p.add_argument("-t", "--threads", type=int, default=1)
    p.add_argument("-r", "--reps", type=int, default=10, help="benchmark repetitions")
    p.add_argument("-w", "--workdir", default="tmp/iree_one")
    p.add_argument("--dump", action="store_true", help="dump the dispatch MLIR / LLVM IR / assembly")
    p.add_argument("--timeout", type=int, default=600, help="per-command timeout in seconds")
    args = p.parse_args()

    m, n, k = args.m, args.n, args.k
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    for c in configs:
        if c not in CONFIGS:
            sys.exit(f"error: unknown config {c!r} (available: {', '.join(CONFIGS)})")
    os.makedirs(args.workdir, exist_ok=True)

    suffix = "_prepackb" if args.prepack_b else ""
    name = f"{m}x{n}x{k}_{args.dtype}{suffix}"
    src = os.path.join(args.workdir, f"mm_{name}.mlir")

    rng = np.random.default_rng(0)
    np_t = MLIR_TYPES[args.dtype]
    a = rng.uniform(-1, 1, (m, k)).astype(np_t)
    b = rng.uniform(-1, 1, (k, n)).astype(np_t)
    with open(src, "w") as f:
        f.write(matmul_mlir(m, n, k, args.dtype, b if args.prepack_b else None))
    a_npy, b_npy = os.path.join(args.workdir, f"a_{name}.npy"), os.path.join(args.workdir, f"b_{name}.npy")
    np.save(a_npy, a)
    inputs = [f"--input=@{a_npy}"]
    if not args.prepack_b:
        np.save(b_npy, b)
        inputs.append(f"--input=@{b_npy}")
    ref = a.astype(np.float64) @ b.astype(np.float64)
    tol = 1e-4 if args.dtype == "f32" else 1e-2

    section(f"Input MLIR: {src}")
    if args.prepack_b:
        # B's hex constant is one huge line; show it shortened.
        for line in open(src):
            if "dense<" in line and len(line) > 160:
                line = line[:110] + f'..." (B, {k}x{n} values) ' + line[line.rindex(">") + 1:]
            print(line, end="")
    else:
        print(open(src).read(), end="")

    summary = []
    for cfg in configs:
        tag = f"{cfg}_{name}"
        vmfb = os.path.join(args.workdir, f"{tag}.vmfb")
        out_npy = os.path.join(args.workdir, f"out_{tag}.npy")
        bench_json = os.path.join(args.workdir, f"bench_{tag}.json")
        common = [f"--module={vmfb}", "--function=mm", *device_flags(args.threads), *inputs]

        section(f"Config {cfg}: iree-compile")
        cmd = [tool(args.iree_bin, "iree-compile"), src, *CONFIGS[cfg], "-o", vmfb]
        if args.dump:
            dump_dir = os.path.join(args.workdir, f"dump_{tag}")
            os.makedirs(dump_dir, exist_ok=True)
            for f in os.listdir(dump_dir):
                os.remove(os.path.join(dump_dir, f))
            cmd.append(f"--iree-hal-dump-executable-files-to={dump_dir}")
        if run_show(cmd, args.timeout).returncode != 0:
            summary.append((cfg, "compile_error", None, None))
            continue
        if args.dump:
            show_dump(dump_dir)

        section(f"Config {cfg}: iree-run-module (correctness)")
        if run_show([tool(args.iree_bin, "iree-run-module"), *common, f"--output=@{out_npy}"],
                    args.timeout).returncode != 0:
            summary.append((cfg, "run_error", None, None))
            continue
        out = np.load(out_npy).astype(np.float64)
        err = float(np.max(np.abs(out - ref)) / max(1.0, float(np.max(np.abs(ref)))))
        status = "ok" if err <= tol else "WRONG"
        print(f"\nmax relative error vs numpy: {err:.2e} -> {status}")

        section(f"Config {cfg}: iree-benchmark-module")
        r = run_show([tool(args.iree_bin, "iree-benchmark-module"), *common,
                      f"--benchmark_repetitions={args.reps}",
                      f"--benchmark_out={bench_json}", "--benchmark_out_format=json"], args.timeout)
        if r.returncode != 0:
            summary.append((cfg, "bench_error", None, None))
            continue
        report = json.load(open(bench_json))
        median = next(x for x in report["benchmarks"] if x.get("aggregate_name") == "median")
        secs = median["real_time"] * {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0}[median["time_unit"]]
        summary.append((cfg, status, secs * 1e3, 2.0 * m * n * k / secs / 1e9))

    section(f"Summary: M={m} N={n} K={k} {args.dtype}, B {'prepacked' if args.prepack_b else 'argument'}, "
            f"{args.threads} thread(s)")
    print(f"{'cfg':<5}{'status':<14}{'median ms':>12}{'GFLOP/s':>10}")
    for cfg, status, ms, gf in summary:
        print(f"{cfg:<5}{status:<14}{(f'{ms:.4f}' if ms else '-'):>12}{(f'{gf:.1f}' if gf else '-'):>10}")
    print("\n(GFLOP/s = 2*M*N*K / median real_time of one @mm call)")


if __name__ == "__main__":
    main()
