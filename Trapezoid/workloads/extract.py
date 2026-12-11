#!/usr/bin/env python
"""Extract real-model sparse matmul workloads (A[MxK] x B[KxN], int16-range) for Trapezoid.
Usage: .venv/bin/python extract.py [--models qwen,gemma,tinyllama] [--seq 1024]
See README.md for what is real vs emulated."""
import os, sys, json, glob, argparse, warnings
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

HERE = os.path.dirname(os.path.abspath(__file__))
HUB = os.path.expanduser("~/.cache/huggingface/hub")
TILE = 256
NTOK = 256
MODELS = {  # key -> (hub dir, display name)
    "qwen": ("models--Qwen--Qwen2.5-0.5B", "Qwen2.5-0.5B"),
    "gemma": ("models--unsloth--gemma-3-270m", "gemma-3-270m"),   # google/ original is gated; unsloth is an ungated byte-identical mirror
    "tinyllama": ("models--TinyLlama--TinyLlama_v1.1", "TinyLlama-1.1B"),
}
WSPARS = [0.5, 0.7, 0.9, 0.95]
ASPARS = [0.5, 0.7, 0.9]
DSA_DENS = [0.125, 0.0625, 0.03125]
FALLBACK_TEXT = ("The history of computing hardware covers the developments from early simple devices to aid calculation "
    "to modern day computers. Before the 20th century, most calculations were done by humans. Mechanical tools to help humans "
    "with digital calculations were then called calculating machines. ") * 40

manifest = []

def snap(key):
    return glob.glob(f"{HUB}/{MODELS[key][0]}/snapshots/*")[0]

def get_text():
    try:
        import pandas as pd
        f = glob.glob(f"{HUB}/datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/test-*.parquet")[0]
        t = " ".join(x for x in pd.read_parquet(f)["text"].tolist()[:400] if x.strip())
        return t, "wikitext-2-raw-v1 test (HF cache)"
    except Exception as e:
        print("wikitext unavailable, fallback text", e)
        return FALLBACK_TEXT, "built-in paragraph"

def qsym(x, scale):
    return np.clip(np.rint(x / scale), -127, 127).astype(np.int16)

def dens(a): return float((a != 0).mean())

def save(name, subdir, kind, model, layer, desc, A, B, meta, extra=None, full_shape=None):
    os.makedirs(f"{HERE}/data/{subdir}", exist_ok=True)
    rel = f"data/{subdir}/{name}.npz"
    assert A.dtype == np.int16 and B.dtype == np.int16 and A.shape[1] == B.shape[0]
    m = dict(name=name, kind=kind, model=model, layer=layer, description=desc,
             shape_A=list(A.shape), shape_B=list(B.shape), shape_C=[A.shape[0], B.shape[1]],
             dA=dens(A), dB=dens(B), full_layer_shape=full_shape, **meta)
    arrs = dict(A=A, B=B, meta=np.array(json.dumps(m)))
    if extra: arrs.update(extra)
    np.savez_compressed(f"{HERE}/{rel}", **arrs)
    m["path"] = rel
    if extra: m["extra_arrays"] = {k: list(v.shape) for k, v in extra.items()}
    manifest.append(m)

def prune_unstructured(W, s):
    k = int(W.numel() * s)
    thr = W.abs().flatten().kthvalue(k).values
    return W * (W.abs() > thr)

def prune_24(W):  # along K (input / reduction dim), keep 2 largest |w| of every 4
    o, i = W.shape
    g = W.abs().reshape(o, i // 4, 4)
    idx = g.topk(2, dim=-1).indices
    m = torch.zeros_like(g).scatter_(-1, idx, 1.0)
    return W * m.reshape(o, i)

def pick_layers(cfg):
    n = cfg.num_hidden_layers
    return sorted(set([0, n // 2, n - 1]))

def attn_layers(cfg):
    n = cfg.num_hidden_layers
    cand = [n // 4, (3 * n) // 4]
    lt = getattr(cfg, "layer_types", None)
    if lt:  # Gemma3: need a full (global) attention layer so context is not window-limited
        cand = [min([i for i in range(n) if lt[i] == "full_attention"], key=lambda i: abs(i - c)) for c in cand]
    return sorted(set(cand))

LIN = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
       "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]

def getmod(layer, path):
    m = layer
    for p in path.split("."): m = getattr(m, p)
    return m

def act_quant(X):  # X [tokens, feat] float -> scale w/ 99.99 percentile clipping
    a = X.abs().flatten()
    if a.numel() > 10_000_000: a = a[torch.randperm(a.numel())[:10_000_000]]
    return float(torch.quantile(a.float(), 0.9999) / 127.0) + 1e-12

# ---------------------------------------------------------------- weights + activations
def do_weights_acts(key, model, tok, ids):
    disp = MODELS[key][1]
    layers = model.model.layers
    sel = pick_layers(model.config)
    cap = {}
    hooks = []
    for li in sel:
        for p in LIN:
            mod = getmod(layers[li], p)
            hooks.append(mod.register_forward_hook(lambda m, i, o, k=(li, p): cap.__setitem__(k, i[0][0].detach().float().clone())))
    with torch.no_grad(): model(ids)
    for h in hooks: h.remove()
    for li in sel:
        for p in LIN:
            mod = getmod(layers[li], p)
            W = mod.weight.detach().float()           # [out, in]
            X = cap[(li, p)]                          # [tokens, in]
            out_f, in_f = W.shape
            M, K = min(TILE, out_f), min(TILE, in_f)
            wscale = float(W.abs().max() / 127.0)     # per-tensor symmetric int8
            xscale = act_quant(X)
            Bq = qsym(X[NTOK:2 * NTOK, :K].T.numpy(), xscale)  # [K, N] dense (input activation tile)
            short = p.split(".")[-1]
            base = f"{key}_L{li}_{short}"
            fs = dict(W=[out_f, in_f], X_tokens=int(X.shape[0]))
            variants = [("dense", W, 0.0)] + [(f"u{int(s*100)}", prune_unstructured(W, s), s) for s in WSPARS] + [("nm24", prune_24(W), 0.5)]
            for vn, Wv, s in variants:
                A = qsym(Wv[:M, :K].numpy(), wscale)
                save(f"w_{base}_{vn}", "weights", "weight", disp, li,
                     f"{disp} layer {li} {short}: {M}x{K} tile of W (out x in), {'dense' if vn=='dense' else ('2:4 structured along K' if vn=='nm24' else f'magnitude-pruned {int(s*100)}% unstructured (layer-global threshold)')}, times dense real input activations ({K}x{NTOK} tokens)",
                     A, Bq, dict(variant=vn, weight_sparsity_target=s, w_scale=wscale, x_scale=xscale,
                                 tile_origin=[0, 0], source="real weights, real activations (wikitext)"), full_shape=fs)
            if short == "down_proj":
                # activation-sparsity workloads: post-SwiGLU/GeLU activations (down_proj input) thresholded TEAL/CATS-style
                Wd = qsym(W[:M, :K].numpy(), wscale)
                Xs = X[NTOK:2 * NTOK, :K]
                natural = qsym(Xs.T.numpy(), xscale)
                ab = X.abs().flatten()
                if ab.numel() > 10_000_000: ab = ab[torch.randperm(ab.numel())[:10_000_000]]
                save(f"a_{base}_natural", "activations", "activation", disp, li,
                     f"{disp} L{li} down_proj: dense W tile x natural post-activation (act*up) int8 activations", Wd, natural,
                     dict(variant="natural", act_sparsity_target=None, w_scale=wscale, x_scale=xscale,
                          source="real weights, real post-activation"), full_shape=fs)
                for s in ASPARS:
                    thr = float(torch.quantile(ab, s))
                    Xt = torch.where(X.abs() > thr, X, torch.zeros_like(X))[NTOK:2 * NTOK, :K]
                    Bt = qsym(Xt.T.numpy(), xscale)
                    save(f"a_{base}_t{int(s*100)}", "activations", "activation", disp, li,
                         f"{disp} L{li} down_proj: dense W tile x activations magnitude-thresholded to {int(s*100)}% zeros (TEAL/CATS-style, layer-global threshold {thr:.4g})",
                         Wd, Bt, dict(variant=f"t{int(s*100)}", act_sparsity_target=s, threshold=thr, w_scale=wscale, x_scale=xscale,
                                      source="real weights, real activations + emulated threshold sparsification"), full_shape=fs)
                    if s in (0.5, 0.9):  # dual sparse: pruned weights x sparse activations (SpMSpM)
                        Wp = prune_unstructured(W, s)
                        save(f"ds_{base}_w{int(s*100)}a{int(s*100)}", "dual", "dual_sparse", disp, li,
                             f"{disp} L{li} down_proj: {int(s*100)}%-pruned W tile x {int(s*100)}%-thresholded activations (both operands sparse)",
                             qsym(Wp[:M, :K].numpy(), wscale), Bt,
                             dict(variant=f"w{int(s*100)}a{int(s*100)}", weight_sparsity_target=s, act_sparsity_target=s,
                                  source="real weights/activations + emulated sparsification"), full_shape=fs)
        print(f"  {disp} layer {li}: weights/acts done", flush=True)

# ---------------------------------------------------------------- attention / DSA emulation
def do_attention(key, model, tok, ids):
    disp = MODELS[key][1]
    cfg = model.config
    layers = model.model.layers
    sel = attn_layers(cfg)
    cap = {}
    hooks = []
    for li in sel:
        def pre(m, args, kwargs, li=li):
            h = kwargs.get("hidden_states", args[0] if args else None)
            cap[li] = (h.detach().float(), tuple(t.detach().float() for t in kwargs["position_embeddings"]))
        hooks.append(layers[li].self_attn.register_forward_pre_hook(pre, with_kwargs=True))
    with torch.no_grad(): model(ids)
    for h in hooks: h.remove()
    L = ids.shape[1]
    nh, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
    causal = torch.tril(torch.ones(L, L, dtype=torch.bool))
    DI, HI = 32, 4  # emulated indexer: 4 heads, 32-dim slices
    for li in sel:
        at = layers[li].self_attn
        x, (cos, sin) = cap[li]
        hd = at.head_dim
        with torch.no_grad():
            q = at.q_proj(x).view(1, L, nh, hd).transpose(1, 2)
            k = at.k_proj(x).view(1, L, nkv, hd).transpose(1, 2)
            v = at.v_proj(x).view(1, L, nkv, hd).transpose(1, 2)
            if hasattr(at, "q_norm"): q = at.q_norm(q); k = at.k_norm(k)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
        scaling = float(at.scaling)
        for head in sorted(set([0, nh // 2])):
            g = head // (nh // nkv)
            qh, kh, vh = q[0, head], k[0, g], v[0, g]              # [L,hd]
            S = (qh @ kh.T) * scaling
            Sm = S.masked_fill(~causal, float("-inf"))
            P_dense = torch.softmax(Sm, -1)
            # emulated lightning indexer: I(t,s)=sum_j w_j ReLU(q_j . k_s), 4 heads, 32-d slices of the real post-RoPE q/k, w_j=1/4 (NOT trained)
            idx_heads = [(head + j) % nh for j in range(HI)]
            qi = q[0, idx_heads][:, :, :DI]                       # [HI,L,DI]
            ki = kh[:, :DI]
            I = torch.relu(torch.einsum("jld,sd->jls", qi, ki)).mean(0).masked_fill(~causal, float("-inf"))
            masks = {}
            for d in DSA_DENS:
                kk = max(1, int(round(d * L)))
                for nm, sc in (("idx", I), ("oracle", Sm)):
                    top = sc.topk(kk, dim=-1)
                    m = torch.zeros(L, L, dtype=torch.bool)
                    m.scatter_(1, top.indices, torch.isfinite(top.values))
                    masks[(nm, d)] = m & causal
            # tiles: last 256 query rows; (a) fully-visible off-diagonal key block, (b) causal diagonal block
            r0 = L - TILE
            tiles = {"offdiag": slice(L - 2 * TILE, L - TILE), "diag": slice(L - TILE, L)}
            qs = float(torch.quantile(torch.cat([qh.abs().flatten(), kh.abs().flatten()]), 0.9999) / 127)
            vs = float(vh.abs().max() / 127)
            full_info = dict(seq_len=L, n_heads=nh, n_kv_heads=nkv, head_dim=hd)
            def pq(P):  # per-row scaled int16 quantization of probabilities (row max -> 32767)
                mx = P.max(-1, keepdim=True).values.clamp_min(1e-30)
                return np.rint((P / mx * 32767).numpy()).astype(np.int16)
            for tn, cs in tiles.items():
                Bv = qsym(vh[cs, :min(hd, TILE)].numpy(), vs)               # [256 keys, d]
                tag = f"{key}_L{li}_h{head}_{tn}"
                outm = {"mask_dense_causal": causal[r0:, cs].numpy()}
                for (nm, d), m in masks.items(): outm[f"mask_{nm}_{d*100:g}"] = m[r0:, cs].numpy()
                save(f"qk_{tag}", "attention", "attn_qk", disp, li,
                     f"{disp} L{li} head {head} Q[256 rows] x K^T[{tn} key block] (int8-quantised real post-RoPE q/k); sparse output masks (causal, DSA-emulated, oracle) stored as extra arrays",
                     qsym(qh[r0:].numpy(), qs), qsym(kh[cs].T.numpy(), qs),
                     dict(variant="qk", source="real q/k; masks emulated", **full_info),
                     extra=outm, full_shape=full_info)
                variants = [("dense_causal", P_dense, causal)]
                for (nm, d), m in masks.items():
                    Pm = torch.softmax(S.masked_fill(~m, float("-inf")), -1)   # DSA: softmax over selected tokens only
                    variants.append((f"{nm}_{d*100:g}", Pm, m))
                for vn, P, m in variants:
                    meta = dict(variant=vn, tile=tn, source="real q/k/v probabilities" if vn == "dense_causal" else
                                ("EMULATED DSA: untrained lightning-indexer proxy on real q/k" if vn.startswith("idx") else "oracle top-k on true scores (upper bound for DSA)"),
                                mask_density_full_LxL=float(m.float().mean()), mask_density_vs_causal=float(m.sum() / causal.sum()), **full_info)
                    if vn != "dense_causal":
                        d = float(vn.split("_")[1]) / 100
                        mo = masks[("oracle", d)]
                        meta["recall_vs_oracle"] = float((m & mo).sum() / mo.sum())
                        meta["attn_mass_retained"] = float((P_dense * m).sum(-1).mean())
                    save(f"pv_{tag}_{vn}", "attention", "attn_pv", disp, li,
                         f"{disp} L{li} head {head}: P[256 q rows x 256 key block '{tn}'] ({vn}, int16 per-row-scaled probs) x V block",
                         pq(P[r0:, cs]), Bv, meta, full_shape=full_info)
        print(f"  {disp} attn layer {li}: done", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen,gemma,tinyllama")
    ap.add_argument("--seq", type=int, default=1024)
    a = ap.parse_args()
    torch.manual_seed(0)
    text, tsrc = get_text()
    print("text source:", tsrc)
    for key in a.models.split(","):
        try:
            p = snap(key)
            tok = AutoTokenizer.from_pretrained(p)
            model = AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.float32).eval()
        except Exception as e:
            print(f"SKIP {key}: {e}"); continue
        ids = tok(text, return_tensors="pt").input_ids[:, :a.seq]
        print(f"{MODELS[key][1]}: tokens={ids.shape[1]}", flush=True)
        do_weights_acts(key, model, tok, ids)
        do_attention(key, model, tok, ids)
        del model
    for m in manifest: m["text_source"] = tsrc
    json.dump(manifest, open(f"{HERE}/manifest.json", "w"), indent=1)
    print("workloads:", len(manifest))

if __name__ == "__main__":
    main()
