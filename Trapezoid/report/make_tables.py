#!/usr/bin/env python3
"""Regenerates report/tables/*.tex with in-cell visuals (heat shading + bars) from the result CSVs.
Palette is shared with plot_results.py / plot_workloads.py."""
import csv, collections, math, subprocess
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; T = HERE / "tables"
COL = dict(DENSE="2a78d6", TRIP="eb6834", TRGT="1baf7a", TRGS="6250d6")
NAME = dict(DENSE="Dense", TRIP="TrIP", TRGT="TrGT", TRGS="TrGS")
SEQ = ["e8f1fc", "cde2fb", "9ec5f4", "6da7ec", "3987e5", "256abf", "184f95", "0d366b"]
gm = lambda x: math.exp(sum(math.log(max(v, 1e-9)) for v in x) / len(x))
def rgb(h): return [int(h[i:i+2], 16) for i in (0, 2, 4)]
def seq(t):                       # t in [0,1] -> hex on blue ramp, plus whether text must be white
    t = min(max(t, 0), 1); p = t * (len(SEQ) - 1); i = min(int(p), len(SEQ) - 2); f = p - i
    a, b = rgb(SEQ[i]), rgb(SEQ[i + 1]); c = [round(a[k] + (b[k] - a[k]) * f) for k in range(3)]
    return "%02x%02x%02x" % tuple(c), (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) < 140
def heat(txt, t):
    h, dark = seq(t); return "\\cellcolor[HTML]{%s}%s" % (h, ("\\textcolor{white}{%s}" % txt) if dark else txt)
def bar(v, vmax, color, maxw=1.05):  # number + proportional bar
    return "%.2f$\\times$ \\textcolor[HTML]{%s}{\\rule{%.2fcm}{0.9ex}}" % (v, color, maxw * min(v / vmax, 1))
def hdr(m): return "\\textcolor[HTML]{%s}{\\textbf{%s}}" % (COL[m], NAME[m])
def save(name, text): (T / name).write_text(text)

# ---------------- synthetic sweep ----------------
def load(p):
    d = {}
    for r in csv.DictReader(open(p)):
        if int(r["M"]) == 16: d[(r["mode"], float(r["dA"]), float(r["dB"]))] = r
    return d
new = load(ROOT / "results/latest/sweep.csv")
old_txt = subprocess.run(["git", "show", "HEAD:Trapezoid/results/latest/sweep.csv"], capture_output=True, text=True, cwd=ROOT).stdout
tmp = Path("/tmp/old_sweep.csv"); tmp.write_text(old_txt); old = load(tmp)
dens = [1.0, .5, .3, .2, .1, .05, .03]
for m in ["TRIP", "TRGT", "TRGS"]:
    S = {(a, b): int(new[("DENSE", a, b)]["cycles"]) / int(new[(m, a, b)]["cycles"]) for a in dens for b in dens}
    mx = math.log(max(S.values()) + 1e-9)
    L = ["\\begin{tabular}{c|" + "c" * len(dens) + "}\\toprule", "$d_A\\backslash d_B$ & " + " & ".join("%g" % d for d in dens) + " \\\\\\midrule"]
    for a in dens:
        L.append("%g & " % a + " & ".join(heat("%.1f" % S[(a, b)], max(0, math.log(max(S[(a, b)], 1))) / mx) for b in dens) + " \\\\")
    save("spd_%s.tex" % m, "\n".join(L + ["\\bottomrule\\end{tabular}", ""]))
L = ["\\begin{tabular}{c|" + "c" * len(dens) + "}\\toprule", "$d_A\\backslash d_B$ & " + " & ".join("%g" % d for d in dens) + " \\\\\\midrule"]
for a in dens:
    cells = []
    for b in dens:
        best = min(["DENSE", "TRIP", "TRGT", "TRGS"], key=lambda m: int(new[(m, a, b)]["cycles"]))
        cells.append("\\cellcolor[HTML]{%s}\\textcolor{white}{%s}" % (COL[best], NAME[best]))
    L.append("%g & " % a + " & ".join(cells) + " \\\\")
save("best.tex", "\n".join(L + ["\\bottomrule\\end{tabular}", ""]))
pts = [(1, 1), (1, .1), (.5, .5), (.2, .2), (.1, .1), (.1, 1), (.03, 1), (.03, .03), (.05, .05)]
L = ["\\begin{tabular}{rr|rr|rr|rr|rr}\\toprule", "$d_A$ & $d_B$ & \\multicolumn{2}{c|}{%s} & \\multicolumn{2}{c|}{%s} & \\multicolumn{2}{c|}{%s} & \\multicolumn{2}{c}{%s}\\\\" % tuple(hdr(m) for m in ["DENSE", "TRIP", "TRGT", "TRGS"]), " & & old & new & old & new & old & new & old & new\\\\\\midrule"]
for a, b in pts:
    row = ["%g" % a, "%g" % b]
    for m in ["DENSE", "TRIP", "TRGT", "TRGS"]:
        o, n = int(old[(m, a, b)]["cycles"]), int(new[(m, a, b)]["cycles"])
        row += [str(o), ("\\cellcolor[HTML]{%s}%d" % ("d9f2e8" if n < o else "fbe3d6" if n > o else "ffffff", n))]
    L.append(" & ".join(row) + " \\\\")
save("before_after.tex", "\n".join(L + ["\\bottomrule\\end{tabular}", ""]))

# ---------------- real workloads ----------------
R = list(csv.DictReader(open(ROOT / "results/workloads/latest/workloads.csv")))
W = collections.defaultdict(dict)
for r in R:
    W[r["workload"]][r["mode"]] = (int(r["cycles_est"]), int(r["roofline_cycles_est"])); W[r["workload"]]["m"] = r
def spd(v, i=1): return {m: v["DENSE"][i] / v[m][i] for m in ["TRIP", "TRGT", "TRGS"]}
def group(fn):
    g = collections.defaultdict(list)
    for n, v in W.items():
        k = fn(v["m"], n)
        if k: g[k].append(v)
    return g
def wl_table(name, fn, order=None):
    g = group(fn); keys = order or sorted(g); vmax = 0; rows = []
    for k in keys:
        vs = g[k]; s = [spd(v) for v in vs]
        r = dict(k=k, n=len(vs), TRIP=gm([x["TRIP"] for x in s]), TRGT=gm([x["TRGT"] for x in s]), TRGS=gm([x["TRGS"] for x in s]),
                 best=gm([max(1, max(x.values())) for x in s]), dA=gm([float(v["m"]["dA"]) for v in vs]), dB=gm([float(v["m"]["dB"]) for v in vs]))
        rows.append(r); vmax = max(vmax, r["best"], r["TRIP"], r["TRGT"], r["TRGS"])
    L = ["\\begin{tabular}{lr|l|l|l|l|rr}\\toprule", "group & n & %s & %s & %s & \\textbf{Trapezoid (best)} & gm $d_A$ & gm $d_B$ \\\\\\midrule" % tuple(hdr(m) for m in ["TRIP", "TRGT", "TRGS"])]
    for r in rows:
        L.append("%s & %d & %s & %s & %s & %s & %.2f & %.2f \\\\" % (str(r["k"]).replace("_", "\\_"), r["n"], bar(r["TRIP"], vmax, COL["TRIP"]), bar(r["TRGT"], vmax, COL["TRGT"]),
                                                              bar(r["TRGS"], vmax, COL["TRGS"]), "\\textbf{%s}" % bar(r["best"], vmax, "0b0b0b"), r["dA"], r["dB"]))
    save("wl_%s.tex" % name, "\n".join(L + ["\\bottomrule\\end{tabular}", ""]))
wl_table("kind", lambda m, n: m["kind"])
wl_table("weightvar", lambda m, n: m["variant"] if m["kind"] == "weight" else None, ["dense", "nm24", "u50", "u70", "u90", "u95"])
wl_table("actvar", lambda m, n: m["variant"] if m["kind"] == "activation" else None, ["natural", "t50", "t70", "t90"])
wl_table("model", lambda m, n: m["model"])
def dsa(m, n):
    if m["kind"] != "attn_pv": return None
    return ("dense causal" if "dense_causal" in n else ("idx " if "_idx_" in n else "oracle ") + n.split("_")[-1] + "\\%")
wl_table("dsa", dsa, ["dense causal", "idx 12.5\\%", "idx 6.25\\%", "idx 3.125\\%", "oracle 12.5\\%", "oracle 6.25\\%", "oracle 3.125\\%"])
g = group(lambda m, n: m["kind"]); rows = []
for k in sorted(g):
    vs = g[k]; f = lambda i: gm([max(1, max(v["DENSE"][i] / v[m][i] for m in ["TRIP", "TRGT", "TRGS"])) for v in vs])
    mem = sum(1 for v in vs for m in ["TRIP", "TRGT", "TRGS"] if v[m][1] > v[m][0]) / (3 * len(vs)); rows.append((k, len(vs), f(0), f(1), mem))
vmax = max(r[2] for r in rows)
L = ["\\begin{tabular}{lr|l|l|l}\\toprule", "kind & n & compute-only & with roofline & sparse-mode runs memory-bound \\\\\\midrule"]
for k, n, a, b, m in rows:
    L.append("%s & %d & %s & %s & %s \\\\" % (k.replace("_", "\\_"), n, bar(a, vmax, "9ec5f4"), bar(b, vmax, "256abf"), heat("%.0f\\%%" % (100 * m), m)))
save("wl_roof.tex", "\n".join(L + ["\\bottomrule\\end{tabular}", ""]))
print("tables written")
