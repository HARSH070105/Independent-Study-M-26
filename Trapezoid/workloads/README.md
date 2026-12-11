# Trapezoid real-model workloads

Regenerate: `python3 -m venv .venv && .venv/bin/pip install torch transformers numpy pandas pyarrow sentencepiece protobuf huggingface_hub && .venv/bin/python extract.py`
(`data/` and `.venv/` are git-ignored; `manifest.json` lists all 624 workloads.)

Each `data/<group>/<name>.npz` holds `A` (MxK int16), `B` (KxN int16), `meta` (JSON string; same record as in `manifest.json`).
The operands are int8-range symmetric-quantised values stored as int16 (attention P uses the full int16 range). Tiles are at most 256x256; `full_layer_shape` in the manifest gives the real layer dimensions for scaling.

## Models (all real weights)
Qwen2.5-0.5B, gemma-3-270m (google/ original is gated -> ungated `unsloth/gemma-3-270m` mirror used), TinyLlama-1.1B (v1.1). Input text: wikitext-2-raw test, 1024 tokens. Layers: first / middle / last block (attention: layers at 1/4 and 3/4 depth; for Gemma a global-attention layer).

## Groups
- `weights/` (378): A = 256x256 top-left tile of W (out x in) of q/k/v/o/gate/up/down; B = real dense input activation of that linear (256 features x 256 tokens, int8 with 99.99-percentile clipping). Variants: `dense`, `u50/u70/u90/u95` (unstructured magnitude pruning with a layer-global threshold, applied to the full matrix then cropped), `nm24` (2:4 along K). REAL weights/activations; pruning is emulated (no retraining, so not accuracy-preserving). Note dense `dA` < 1 is from int8 rounding to zero (natural quantisation sparsity), not pruning. Where out-dim < 256 (k/v proj) M is smaller.
- `activations/` (36): down_proj, A = dense W tile, B = post-SwiGLU/GeLU activation (act*up) tile: `natural` (quantised only) or `t50/t70/t90` (magnitude threshold giving that fraction of zeros, TEAL/CATS-style, layer-global threshold). Real activations, emulated sparsification.
- `dual/` (18): pruned W (50/90%) x thresholded activations (both sparse).
- `attention/` (192): per model, 2 layers, 2 heads (0 and n/2), seq len 1024, last 256 query rows against two 256-key blocks: `offdiag` (fully visible) and `diag` (causal triangle).
  - `qk_*`: A = Q (256xd), B = K^T (dx256) real post-RoPE (Gemma: after q/k-norm) projections; extra arrays `mask_*` are the sparse OUTPUT masks (causal, DSA-emulated, oracle).
  - `pv_*`: A = attention probability tile P (per-row scaled so row max = 32767), B = V block. Variants: `dense_causal` (real softmax), `idx_{12.5,6.25,3.125}` and `oracle_{...}` = top-k per row, softmax renormalised over selected keys (DSA behaviour), k = density*1024 (128/64/32).

## DeepSeek Sparse Attention: what is real vs emulated
- NOT real: the DeepSeek-V3.2-Exp checkpoint (685B) was not run, and its trained lightning indexer weights are unavailable. The only public DSA-architecture checkpoints on HF are tiny random-init test models (e.g. katuni4ka/tiny-random-deepseek_v32, 17 MB; hyper-accel/tiny-random-deepseek-v32) whose weights are random, so they were not used (their attention would be meaningless); not loadable in transformers 4.57 without remote code either.
- Emulated indexer (`idx_*`): I(t,s) = sum_j w_j ReLU(q_j . k_s), with 4 indexer "heads" = real post-RoPE q of heads h..h+3 (32-dim slices), one shared real key slice, w_j = 1/4. This is an untrained proxy: it is only a stand-in with the DSA functional form (ReLU, head-sum, top-k per row), and its quality (see `recall_vs_oracle`, `attn_mass_retained` in meta) is generally poor (recall 15-47%). Use `oracle_*` as the optimistic bound (a well-trained indexer would sit between).
- Real DSA uses k=2048 of up to 128K context (1.6%); here seq=1024 so densities 12.5/6.25/3.1% are of the context length. Early rows have < k keys so they attend to all of them; meta reports `mask_density_vs_causal` and `mask_density_full_LxL`. Tile `dA` can differ strongly from global density because selected keys cluster (e.g. attention-sink columns), so use meta + tile density together.
- Single-head Q/K/V and tile cropping are a simplification of the full multi-head, long-context workload.

## Other caveats
- Tiles are cropped (top-left of weights), so structure beyond 256x256 is not captured; pruning thresholds are layer-global though.
- Quantisation is simple per-tensor symmetric int8; no calibration beyond percentile clipping of activations.
