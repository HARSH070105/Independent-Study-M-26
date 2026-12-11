#!/usr/bin/env python3
"""Plots for run_workloads.py output. Usage: python3 plot_workloads.py [results/workloads/latest]
Figures: fig_wl_speedup_by_kind.png (geomean speedup vs Dense per dataflow, per workload kind),
fig_wl_best_dataflow.png (which dataflow wins, by density), fig_wl_speedup_vs_density.png (every workload),
fig_wl_flow_<name>.png (operand sparsity maps + per-mode cycles for a few showcase workloads)."""
import csv, sys, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
d = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "workloads" / "latest"
rows = list(csv.DictReader(open(d / "workloads.csv")))
MODES = ["DENSE", "TRIP", "TRGT", "TRGS"]; # One palette shared with plot_results.py / the LaTeX report: dataflow identity colours are fixed everywhere.
from matplotlib.colors import LinearSegmentedColormap
COL = dict(DENSE="#2a78d6", TRIP="#eb6834", TRGT="#1baf7a", TRGS="#6250d6", TRAPEZOID="#0b0b0b")
SEQ = ["#e8f1fc", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]   # blue sequential (magnitude)
CMAP = LinearSegmentedColormap.from_list("seqblue", SEQ)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.titlecolor": "#0b0b0b", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
COLUMN = "roofline_cycles_est"   # max(compute cycles, off-chip words / BW); use cycles_est for compute-only
W = defaultdict(dict)
for r in rows:
    W[r["workload"]]["meta"] = r; W[r["workload"]][r["mode"]] = int(r[COLUMN]); W[r["workload"]]["c_" + r["mode"]] = int(r["cycles_est"])
W = {k: v for k, v in W.items() if all(m in v for m in MODES)}
def spd(v): return {m: v["DENSE"] / max(v[m], 1) for m in MODES}
for v in W.values():
    v["spd"] = spd(v); v["spd"]["TRAPEZOID"] = max(v["spd"].values())  # best dataflow per workload (Trapezoid picks per-op)
    v["best"] = max(MODES, key=lambda m: v["spd"][m])
kinds = sorted({v["meta"]["kind"] for v in W.values()})
gm = lambda x: float(np.exp(np.mean(np.log(np.maximum(x, 1e-9)))))

# 1. geomean speedup by kind
fig, ax = plt.subplots(figsize=(10, 4.5)); series = MODES[1:] + ["TRAPEZOID"]; w = 0.2
for i, s in enumerate(series):
    bars = ax.bar(np.arange(len(kinds)) + i * w, [gm([v["spd"][s] for v in W.values() if v["meta"]["kind"] == k]) for k in kinds], w, label=s, color=COL[s])
    ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=1.5, color="#52514e")
ax.axhline(1, c="#898781", lw=.8, ls="--"); ax.set_xticks(np.arange(len(kinds)) + 1.5 * w); ax.set_xticklabels(kinds)
ax.set_ylabel("geomean speedup vs Dense IP"); ax.set_title("Trapezoid on real-model workloads (best-of-4 dataflows = Trapezoid)"); ax.legend()
fig.tight_layout(); fig.savefig(d / "fig_wl_speedup_by_kind.png", dpi=150); plt.close(fig)

# 2. speedup vs combined density
fig, ax = plt.subplots(figsize=(8, 5))
for m in MODES[1:] + ["TRAPEZOID"]:
    ax.scatter([float(v["meta"]["dA"]) * float(v["meta"]["dB"]) for v in W.values()], [v["spd"][m] for v in W.values()], s=14, alpha=.6, c=COL[m], label=m)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("dA x dB"); ax.set_ylabel("speedup vs Dense"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(d / "fig_wl_speedup_vs_density.png", dpi=150); plt.close(fig)

# 3. winning dataflow by kind
fig, ax = plt.subplots(figsize=(8, 4)); bot = np.zeros(len(kinds))
for m in MODES:
    c = np.array([sum(1 for v in W.values() if v["meta"]["kind"] == k and v["best"] == m) for k in kinds], float)
    ax.bar(kinds, c, bottom=bot, color=COL[m], label=m); bot += c
ax.set_ylabel("# workloads won"); ax.legend(); ax.set_title("Best dataflow per workload")
fig.tight_layout(); fig.savefig(d / "fig_wl_best_dataflow.png", dpi=150); plt.close(fig)

# 4. showcase weight-flow figures: operand sparsity + cycles per dataflow
man = {m["name"]: m for m in json.load(open(HERE / "workloads" / "manifest.json"))}
show = []
for k in kinds:
    c = sorted([n for n, v in W.items() if v["meta"]["kind"] == k], key=lambda n: W[n]["spd"]["TRAPEZOID"])
    if c: show += [c[-1], c[0]] if len(c) > 1 else c
for n in show[:12]:
    z = np.load(HERE / "workloads" / man[n]["path"], allow_pickle=True)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    for a_, (X, t) in zip(axs[:2], [(z["A"], "A (stationary/left)"), (z["B"], "B (streamed/right)")]):
        sub = (X != 0)[:256, :256].astype(float); h, wd = sub.shape; f = max(1, h // 64, wd // 64)
        sub = sub[: h // f * f, : wd // f * f].reshape(h // f, f, wd // f, f).mean((1, 3))
        a_.imshow(sub, cmap=CMAP, vmin=0, vmax=1, aspect="auto"); a_.set_title(f"{t}: nnz map (density {float((X!=0).mean()):.2f})", fontsize=9)
    axs[2].bar(MODES, [W[n][m] for m in MODES], color=[COL[m] for m in MODES]); axs[2].set_ylabel("est. cycles"); axs[2].set_title(f"best: {W[n]['best']} ({W[n]['spd']['TRAPEZOID']:.1f}x)", fontsize=9)
    fig.suptitle(n, fontsize=10); fig.tight_layout(); fig.savefig(d / f"fig_wl_flow_{n}.png", dpi=110); plt.close(fig)
# 5. DeepSeek-style sparse attention: speedup vs top-k density (P x V), idx = emulated lightning indexer, oracle = true top-k
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, sel in zip(axs, ["idx", "oracle"]):
    for md in MODES[1:] + ["TRAPEZOID"]:
        xs, ys = [], []
        for lab, key in [("dense\ncausal", "dense_causal"), ("12.5%", f"{sel}_12.5"), ("6.25%", f"{sel}_6.25"), ("3.1%", f"{sel}_3.125")]:
            vs = [v for n, v in W.items() if n.startswith("pv_") and n.endswith("_" + key)]
            if vs: xs.append(lab); ys.append(gm([v["spd"][md] for v in vs]))
        ax.plot(xs, ys, marker="o", label=md, color=COL[md])
    ax.set_title(f"attention P x V, top-k via {sel}"); ax.set_xlabel("selected keys / context"); ax.axhline(1, c="#898781", lw=.8, ls="--"); ax.grid(alpha=.3)
axs[0].set_ylabel("geomean speedup vs Dense IP"); axs[0].legend()
fig.suptitle("DeepSeek Sparse Attention pattern on Trapezoid (emulated DSA on real small-model Q/K/V)"); fig.tight_layout()
fig.savefig(d / "fig_wl_dsa_attention.png", dpi=150); plt.close(fig)
with open(d / "workload_summary.md", "w") as f:
    f.write("| kind | n | geomean speedup TrIP | TrGT | TrGS | Trapezoid (best) |\n|---|---|---|---|---|---|\n")
    for k in kinds:
        vs = [v for v in W.values() if v["meta"]["kind"] == k]
        f.write(f"| {k} | {len(vs)} | " + " | ".join(f"{gm([v['spd'][m] for v in vs]):.2f}x" for m in MODES[1:] + ["TRAPEZOID"]) + " |\n")
print(open(d / "workload_summary.md").read())
