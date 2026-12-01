#!/usr/bin/env python3
"""Speedup of configs C and C2 over B (IREE) on model GEMM shapes: Qwen linear
layers over M = 1..16384 tokens and ResNet50 convolutions as im2col GEMMs.
B is packed offline (parameter encoder), so each call is pack A + mmt4d +
unpack. Reads <arch dir>/<model>_paramb_run_*.csv (median over runs). If
<model>_paramb_c2fix_run_*.csv exist (C2 rerun after the arm64 12x8 fix), their
C2 replaces the original C2, which is kept as config C2old (gray, dashed).

One row per architecture.
  qwen:     one column per layer shape (N x K), speedup vs M (log2); the
            M = 1-only shapes (LM head, ...) are listed in the panel title row.
  resnet50: speedup per layer (bars, C and C2), in the order of the CSV.

    .venv/bin/python scripts/plot_iree_models.py --model qwen2_1.5b
    .venv/bin/python scripts/plot_iree_models.py --model resnet50
"""
import argparse
import csv
import glob
import os
import statistics
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

ARCHS = [  # title, results directory
    ("Apple M4 (NEON)", "results/iree_e2e/m4"),
    ("Xeon Gold 6252 (AVX-512)", "results/iree_e2e_x86/sorgan-cpu1"),
    ("Xeon E-2224 (AVX2)", "results/iree_e2e_x86/sorgan-cpu6"),
]
CONFIGS = {  # config: label, color, marker (same as plot_iree_e2e.py)
    "C": ("C: ukr, IREE tile shapes", "#eb6834", "s"),
    "C2": ("C2: ukr, ukr tile shapes", "#1baf7a", "^"),
    "C2old": ("C2 before the tile fixes", "#9b9a93", "v"),
}
TITLES = {
    "qwen2_1.5b": "qwen2-1.5b",
    "qwen2.5_0.5b": "qwen2.5-0.5b",
    "resnet50": "ResNet50 (im2col, batch 1)",
}
LAYER_NAMES = {  # (N, K) -> layer
    (1536, 1536): "q / o proj", (256, 1536): "k / v proj", (8960, 1536): "MLP up / gate",
    (1536, 8960): "MLP down", (151936, 1536): "LM head",
    (896, 896): "q / o proj", (4864, 896): "MLP up / gate", (896, 4864): "MLP down",
    (151936, 896): "LM head", (128, 896): "k / v proj",
}
INK, MUTED, GRID = "#1f1f1d", "#6b6a63", "#e1e0d9"


def load(directory, model):
    """{(M, N, K, config): median GFLOP/s}, list of shapes in file order, #runs."""
    runs, order = defaultdict(list), []
    files = sorted(glob.glob(os.path.join(directory, f"{model}_paramb_run_*.csv")))
    for f in files:
        for r in csv.DictReader(open(f)):
            s = (int(r["M"]), int(r["N"]), int(r["K"]))
            if s not in order:
                order.append(s)
            if r["status"] == "ok":
                runs[(*s, r["config"])].append(float(r["gflops"]))
    fix = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(directory, f"{model}_paramb_c2fix_run_*.csv"))):
        for r in csv.DictReader(open(f)):
            if r["status"] == "ok" and r["config"] == "C2":
                fix[(int(r["M"]), int(r["N"]), int(r["K"]), "C2")].append(float(r["gflops"]))
    for k in fix:
        if k in runs:
            runs[(*k[:3], "C2old")] = runs[k]
        runs[k] = fix[k]
    return {k: statistics.median(v) for k, v in runs.items()}, order, len(files)


def speedup(data, s, cfg):
    b, c = data.get((*s, "B")), data.get((*s, cfg))
    return c / b if b and c else None


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.axhline(1.0, color=MUTED, linewidth=1, linestyle="--", zorder=1)


def plot_qwen(model, archs, out):
    loaded = [(t, *load(d, model)) for t, d in archs]
    shapes = next(o for _, _, o, n in loaded if n)
    layers = []  # (N, K) swept over M, in file order
    for m, n, k in shapes:
        if sum(1 for s in shapes if s[1:] == (n, k)) > 1 and (n, k) not in layers:
            layers.append((n, k))
    singles = [s for s in shapes if sum(1 for x in shapes if x[1:] == s[1:]) == 1]

    fig, axes = plt.subplots(len(loaded), len(layers), figsize=(3.6 * len(layers), 2.7 * len(loaded)),
                             sharex=True, sharey="row", squeeze=False)
    for row, (title, data, _, nruns) in enumerate(loaded):
        for col, (n, k) in enumerate(layers):
            ax = axes[row][col]
            style(ax)
            for cfg, (label, color, marker) in CONFIGS.items():
                pts = [(m, speedup(data, (m, n, k), cfg)) for m, nn, kk in shapes if (nn, kk) == (n, k)]
                pts = [(m, v) for m, v in pts if v is not None]
                if pts:
                    old = cfg == "C2old"
                    ax.plot(*zip(*pts), color=color, marker=marker, markersize=4 if old else 5,
                            linewidth=1.2 if old else 2, linestyle="--" if old else "-", label=label,
                            zorder=2 if old else 3)
            ax.set_xscale("log", base=2)
            ticks = [1, 4, 16, 64, 256, 1024, 4096, 16384]
            ax.set_xticks(ticks, [f"{t // 1024}K" if t >= 1024 else str(t) for t in ticks])
            ax.minorticks_off()
            if row == 0:
                ax.set_title(f"{LAYER_NAMES.get((n, k), '')}  N×K = {n}×{k}", fontsize=9, color=INK)
            if col == 0:
                runs = f"{nruns} run{'s' if nruns != 1 else ''}" if nruns else "no data yet"
                ax.set_ylabel(f"{title}\n({runs})\nspeedup over B", fontsize=8, color=INK)
            if row == len(loaded) - 1:
                ax.set_xlabel("M (tokens)", fontsize=8, color=INK)
            if not nruns:
                ax.text(0.5, 0.5, "no data yet", transform=ax.transAxes, ha="center", color=MUTED)
        # M = 1-only shapes: one text line per architecture row
        notes = []
        for s in singles:
            vals = [speedup(data, s, c) for c in ("C", "C2")]
            if any(v is not None for v in vals):
                notes.append(f"{LAYER_NAMES.get(s[1:], '')} {s[0]}×{s[1]}×{s[2]}: "
                             + " / ".join(f"{c} {v:.2f}×" for c, v in zip(("C", "C2"), vals) if v is not None))
        if notes:
            axes[row][-1].text(1.03, 0.5, "\n".join(notes), transform=axes[row][-1].transAxes,
                               fontsize=7.5, color=INK, va="center")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"{TITLES[model]}: speedup over IREE (B), B packed offline, f32, 1 thread",
                 fontsize=11, color=INK, y=1.04)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")


def plot_resnet(model, archs, out):
    loaded = [(t, *load(d, model)) for t, d in archs]
    shapes = next(o for _, _, o, n in loaded if n)
    x = np.arange(len(shapes))
    cfgs = [c for c in CONFIGS if any(speedup(d, s, c) for _, d, _, _ in loaded for s in shapes)]
    w = 0.8 / len(cfgs)
    fig, axes = plt.subplots(len(loaded), 1, figsize=(13, 2.8 * len(loaded)), sharex=True, squeeze=False)
    for row, (title, data, _, nruns) in enumerate(loaded):
        ax = axes[row][0]
        style(ax)
        for i, cfg in enumerate(cfgs):
            label, color, _ = CONFIGS[cfg]
            vals = [speedup(data, s, cfg) or 0 for s in shapes]
            ax.bar(x + (i - (len(cfgs) - 1) / 2) * w, vals, w - 0.03, color=color, label=label, zorder=2)
        runs = f"{nruns} run{'s' if nruns != 1 else ''}" if nruns else "no data yet"
        ax.set_ylabel(f"{title}\n({runs})\nspeedup over B", fontsize=8, color=INK)
        if not nruns:
            ax.text(0.5, 0.5, "no data yet", transform=ax.transAxes, ha="center", color=MUTED)
    axes[-1][0].set_xticks(x, [f"{m}×{n}×{k}" for m, n, k in shapes], rotation=60, ha="right", fontsize=7.5)
    axes[-1][0].set_xlabel("layer (M×N×K)", fontsize=8, color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"{TITLES[model]}: speedup over IREE (B), B packed offline, f32, 1 thread",
                 fontsize=11, color=INK, y=1.04)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(TITLES))
    p.add_argument("-o", "--output", help="default results/plots/iree_models_<model>.png")
    args = p.parse_args()
    out = args.output or f"results/plots/iree_models_{args.model}.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    (plot_resnet if args.model == "resnet50" else plot_qwen)(args.model, ARCHS, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
