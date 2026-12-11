#!/usr/bin/env python3
"""Run real-model workloads (workloads/manifest.json) through the Trapezoid RTL.

Each workload's A (MxK) x B (KxN) is cut into RTL-sized tiles (hardware.MAXM x MAXK x MAXN from
parameters.json); a seeded sample of up to --tiles tiles per workload (non-empty tiles preferred
proportionally) is simulated on all 4 dataflows, every output checked vs reference matmul.
Per-tile counters are scaled by (total tiles / sampled tiles) to estimate full-workload cycles.

  python3 run_workloads.py                          # all workloads, 4 tiles each
  python3 run_workloads.py --filter qwen --tiles 8 --jobs 8
  python3 run_workloads.py --kind attn_pv --filter dsa
Output: results/workloads/<stamp>/tiles.csv + workloads.csv (one row per workload x mode); results/workloads/latest -> copy.
"""
import argparse, csv, json, os, shutil, subprocess, sys, datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = ["mfiu.sv", "trip_row.sv", "trgt_sub.sv", "trgs_row.sv", "trapezoid_top.sv", "tb_workload.sv"]
MODES = ["DENSE", "TRIP", "TRGT", "TRGS"]

def traffic_words(mode, A, B):
    """Compulsory off-chip traffic (in 'words') of one tile, per dataflow (infinite on-chip cache inside the tile).
    Formats follow paper Sec III-A/B: Dense = raw; TrIP = bitmask-compressed (nnz + 1 mask bit/element);
    TrGT/TrGS = CSR-like fibers (value + 0.5 word coordinate per nnz, 1 pointer word per fiber)."""
    M, K = A.shape; N = B.shape[1]
    ma, mb = (A != 0), (B != 0)
    nzA, nzB = int(ma.sum()), int(mb.sum())
    nzC = int(((ma.astype(np.int32) @ mb.astype(np.int32)) > 0).sum())
    if mode == "DENSE": return M * K + K * N + M * N
    if mode == "TRIP": return nzA + M * K / 16 + nzB + K * N / 16 + nzC + M * N / 16
    touched = ma.any(axis=0)                       # B rows actually fetched by Gustavson
    bt = int(mb[touched].sum()); nrow = int(touched.sum())
    return 1.5 * nzA + M + 1.5 * bt + nrow + 1.5 * nzC + M

def pad(x, m, k):
    out = np.zeros((m, k), dtype=np.int64); out[:x.shape[0], :x.shape[1]] = x; return out

def tiles_for(A, B, TM, TK, TN, n, rng):
    M, K = A.shape; N = B.shape[1]
    grid = [(i, k, j) for i in range(0, M, TM) for k in range(0, K, TK) for j in range(0, N, TN)]
    total = len(grid)
    pick = grid if total <= n else [grid[x] for x in sorted(rng.choice(total, n, replace=False))]
    out = []
    for i, k, j in pick:
        out.append((pad(A[i:i+TM, k:k+TK], TM, TK), pad(B[k:k+TK, j:j+TN], TK, TN)))
    return out, total

def run_batch(args_):
    name, tiles, hw, vvp, outdir = args_
    d = Path("/tmp/trapwl") / outdir.name / name[-60:]; d.mkdir(parents=True, exist_ok=True)
    with open(d / "tiles.hex", "w") as f:
        for a, b in tiles:
            for v in list(a.flatten()) + list(b.flatten()):
                f.write("%04x\n" % (int(v) & 0xFFFF))
    csvp = d / "out.csv"
    r = subprocess.run([vvp, str(outdir / "tb.vvp"), f"+tiles={d/'tiles.hex'}", f"+ntiles={len(tiles)}", f"+out={csvp}"],
                       capture_output=True, text=True, timeout=3600)
    ok = "PASS" in r.stdout
    rows = list(csv.DictReader(open(csvp))) if csvp.exists() else []
    shutil.rmtree(d, ignore_errors=True)
    return name, ok, rows, r.stdout[-300:]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "parameters.json"))
    ap.add_argument("--manifest", default=str(HERE / "workloads" / "manifest.json"))
    ap.add_argument("--filter", default=None, help="substring of workload name")
    ap.add_argument("--kind", default=None)
    ap.add_argument("--tiles", type=int, default=4)
    ap.add_argument("--max-workloads", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--tile-m", type=int, default=0); ap.add_argument("--tile-k", type=int, default=0); ap.add_argument("--tile-n", type=int, default=0)
    ap.add_argument("--bw", type=float, default=2.0, help="off-chip words/cycle (paper: 2TB/s vs 16384 MACs, scaled to NROWS*NMUL=64 MACs -> ~2)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    iv, vvp = shutil.which("iverilog"), shutil.which("vvp")
    if not iv: sys.exit("iverilog not found (brew install icarus-verilog)")
    cfg = json.load(open(a.config)); hw = dict(cfg["hardware"])
    # tile = matrix dims of parameters.json (the RTL memory is sized exactly to the tile)
    TM, TK, TN = a.tile_m or cfg["matrix"]["M"], a.tile_k or cfg["matrix"]["K"], a.tile_n or cfg["matrix"]["N"]
    hw["MAXM"], hw["MAXK"], hw["MAXN"] = TM, TK, TN
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = HERE / "results" / "workloads" / stamp; outdir.mkdir(parents=True, exist_ok=True)
    defs = [f"-Ptb_workload.{k}={hw[k]}" for k in ["MAXM", "MAXK", "MAXN", "NROWS", "KT", "RA", "CB", "NMUL", "W"]]
    subprocess.run([iv, "-g2012", *defs, "-o", str(outdir / "tb.vvp"), *[str(HERE / s) for s in SRC]], check=True)
    man = json.load(open(a.manifest))
    if a.filter: man = [m for m in man if a.filter in m["name"]]
    if a.kind: man = [m for m in man if m["kind"] == a.kind]
    if a.max_workloads: man = man[:a.max_workloads]
    rng = np.random.default_rng(a.seed)
    jobs, meta, traffic = [], {}, {}
    for m in man:
        z = np.load(HERE / "workloads" / m["path"], allow_pickle=True)
        Af, Bf = z["A"].astype(np.int64), z["B"].astype(np.int64)
        traffic[m["name"]] = {md: traffic_words(md, Af, Bf) for md in MODES}
        tl, total = tiles_for(z["A"].astype(np.int64), z["B"].astype(np.int64), TM, TK, TN, a.tiles, rng)
        meta[m["name"]] = (m, total, len(tl)); jobs.append((m["name"], tl, hw, vvp, outdir))
    print(f"{len(jobs)} workloads, tile {TM}x{TK}x{TN}, <= {a.tiles} tiles each, {a.jobs} parallel sims", flush=True)
    wrows, trows, bad = [], [], 0
    with ThreadPoolExecutor(a.jobs) as ex:
        for n, (name, ok, rows, tail) in enumerate(ex.map(run_batch, jobs), 1):
            m, total, ns = meta[name]
            if not ok: bad += 1; print("FAIL", name, tail)
            scale = total / max(ns, 1)
            for mode in MODES:
                rs = [r for r in rows if r["mode"] == mode]
                if not rs: continue
                s = lambda k: sum(int(r[k]) for r in rs)
                words = traffic[name][mode]            # whole-workload compulsory traffic (operands fit the on-chip cache)
                roof = max(s("cycles") * scale, words / a.bw)
                wrows.append(dict(workload=name, kind=m["kind"], model=m.get("model", ""), variant=m.get("variant", ""),
                    mode=mode, dA=m["dA"], dB=m["dB"], tiles_total=total, tiles_sampled=ns,
                    cycles_est=round(s("cycles") * scale), words_est=round(words), roofline_cycles_est=round(roof), eff_macs_est=round(s("eff_macs") * scale),
                    issued_macs_est=round(s("issued_macs") * scale), bnnz_est=round(s("b_nnz_streamed") * scale),
                    all_ok=all(r["ok"] == "1" for r in rs)))
            for r in rows: trows.append(dict(workload=name, **r))
            if n % 25 == 0: print(f"  {n}/{len(jobs)}", flush=True)
    shutil.rmtree(outdir / "tmp", ignore_errors=True)
    for fn, rows in [("workloads.csv", wrows), ("tiles.csv", trows)]:
        if rows:
            with open(outdir / fn, "w", newline="") as f:
                w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    latest = HERE / "results" / "workloads" / "latest"
    shutil.rmtree(latest, ignore_errors=True); shutil.copytree(outdir, latest)
    print(f"done: {len(wrows)} rows, {bad} failing workloads -> {outdir}")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
