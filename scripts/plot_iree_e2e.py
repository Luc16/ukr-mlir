#!/usr/bin/env python3
"""Plot the end-to-end IREE comparison (configs B, C, C2; SUMMARY.md 5.A) on
Apple M4, AVX-512 (sorgan-cpu1) and AVX2 (sorgan-cpu6), with B prepacked as a
module constant (--mode prepack, prepackb_run_*.csv), passed as an argument
(--mode arg, argb_run_*.csv) or packed offline by IREE's parameter encoder
(--mode param, paramb_run_*.csv).

Top row: GFLOP/s vs M for N x K = 1024 x 1024 (or --nk), one line per config.
Bottom row: speedup over B (IREE) of C and C2 on the larger shapes.
Several runs of the same row are reduced to the median.

    .venv/bin/python scripts/plot_iree_e2e.py --mode prepack -o results/plots/iree_e2e_prepackb.png
    .venv/bin/python scripts/plot_iree_e2e.py --mode arg     -o results/plots/iree_e2e_argb.png
"""
import argparse
import csv
import glob
import os
import statistics
from collections import defaultdict

import matplotlib.pyplot as plt

ARCHS = [  # title, results directory
    ("Apple M4 (NEON)", "results/iree_e2e/m4"),
    ("Xeon Gold 6252 (AVX-512)", "results/iree_e2e_x86/sorgan-cpu1"),
    ("Xeon E-2224 (AVX2)", "results/iree_e2e_x86/sorgan-cpu6"),
]
MODES = {  # mode: CSV prefix, title text
    "prepack": ("prepackb", "B prepacked"),
    "arg": ("argb", "B as an argument (packed on every call)"),
    "param": ("paramb", "B packed offline (IREE parameter encoder)"),
}
CONFIGS = {  # config: label, color, marker
    "B": ("B: IREE ukernels", "#2a78d6", "o"),
    "C": ("C: ukr, IREE tile shapes", "#eb6834", "s"),
    "C2": ("C2: ukr, ukr tile shapes", "#1baf7a", "^"),
}
LARGE = [(100, 200, 50), (256, 256, 256), (512, 512, 512), (1024, 1024, 1024)]
INK, MUTED, GRID = "#1f1f1d", "#6b6a63", "#e1e0d9"


def load(pattern):
    """({(M, N, K, config): median GFLOP/s over all matching CSVs},
    number of CSVs, largest max/min - 1 of a row over the CSVs)."""
    runs = defaultdict(list)
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no CSV matches {pattern}")
    for f in files:
        for r in csv.DictReader(open(f)):
            if r["status"] == "ok":
                runs[(int(r["M"]), int(r["N"]), int(r["K"]), r["config"])].append(float(r["gflops"]))
    spread = max(max(v) / min(v) - 1 for v in runs.values())
    return {k: statistics.median(v) for k, v in runs.items()}, len(files), spread


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelsize=8)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=MODES, default="prepack", help="B prepacked or as an argument")
    p.add_argument("-o", "--output", help="default results/plots/iree_e2e_<prefix>.png")
    p.add_argument("--nk", default="1024x1024", help="N x K of the small-M sweep (default 1024x1024)")
    args = p.parse_args()
    N, K = map(int, args.nk.split("x"))
    prefix, mode_title = MODES[args.mode]
    output = args.output or f"results/plots/iree_e2e_{prefix}.png"
    nruns, spread = set(), 0.0

    fig, axes = plt.subplots(2, len(ARCHS), figsize=(13, 7.5), gridspec_kw={"height_ratios": [3, 2]})
    for col, (title, rdir) in enumerate(ARCHS):
        d, n, s = load(f"{rdir}/{prefix}_run_*.csv")
        nruns.add(n)
        spread = max(spread, s)
        top, bot = axes[0][col], axes[1][col]

        ms = sorted({k[0] for k in d if k[1:3] == (N, K) and k[0] <= 16})
        for cfg, (label, color, marker) in CONFIGS.items():
            xs = [m for m in ms if (m, N, K, cfg) in d]
            top.plot(xs, [d[(m, N, K, cfg)] for m in xs], color=color, marker=marker,
                     markersize=5, linewidth=2, label=label)
        top.set_title(title, fontsize=11, color=INK, loc="left")
        top.set_xticks(ms)
        top.set_xlabel(f"M  (N = {N}, K = {K})", fontsize=9, color=MUTED)
        top.set_ylim(bottom=0)
        if col == 0:
            top.set_ylabel("GFLOP/s (1 thread, f32)", fontsize=9, color=MUTED)
        style(top)

        shapes = [s for s in LARGE if s + ("B",) in d]
        width = 0.36
        for i, cfg in enumerate(("C", "C2")):
            label, color, _ = CONFIGS[cfg]
            js = [j for j, s in enumerate(shapes) if s + (cfg,) in d]
            xs = [j + (i - 0.5) * (width + 0.04) for j in js]
            ys = [d[shapes[j] + (cfg,)] / d[shapes[j] + ("B",)] for j in js]
            bars = bot.bar(xs, [y - 1 for y in ys], width, bottom=1, color=color, label=label)
            for b, y in zip(bars, ys):
                off = 3 if y >= 1 else -10
                bot.annotate(f"{y:.2f}", (b.get_x() + b.get_width() / 2, y), xytext=(0, off),
                             textcoords="offset points", ha="center", fontsize=7, color=INK)
        bot.axhline(1, color=MUTED, linewidth=1)
        bot.set_xticks(range(len(shapes)))
        bot.set_xticklabels(["100×200×50" if s[0] == 100 else f"{s[0]}³" for s in shapes])
        lo = min([p.get_y() + p.get_height() for p in bot.patches] + [1])
        hi = max([p.get_y() + p.get_height() for p in bot.patches] + [1])
        bot.set_ylim(min(0.6, lo - 0.08), max(1.4, hi + 0.08))
        if col == 0:
            bot.set_ylabel("speedup over B (IREE)", fontsize=9, color=MUTED)
        style(bot)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"IREE end to end, {mode_title}: IREE ukernels vs ukr-mlir tile functions",
                 fontsize=12, color=INK, y=1.04)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    runs = ("one run" if nruns == {1} else
            f"median of {'/'.join(map(str, sorted(nruns)))} runs (largest run-to-run spread {spread:.0%})")
    fig.text(0.01, 0.0, f"1 thread, f32, 10 reps per run, {runs}. Bottom: 100×200×50 and the squares, "
             "speedup = time(B) / time(config).", fontsize=7.5, color=MUTED)
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight", facecolor="white")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
