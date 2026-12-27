# unbound-dflash2-qat

**Lossless Dynamic `24/32`-Node Speculative Tree Decoding & 4-Bit `NVFP4` Quantization-Aware Distillation (QAT) of Meta's DFlash-2 Parallel Block Drafter for [`nokeepai/Muse-Glimmer-1.5-30B-Unbound`](https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound) on NVIDIA Blackwell (`sm_121a` GB10 / `sm_120a`).**

- **Distilled `1.84 GiB` NVFP4 Weights on Hugging Face:** [`porkr/Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant`](https://huggingface.co/porkr/Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant)
- **Target Teacher Model:** [`nokeepai/Muse-Glimmer-1.5-30B-Unbound`](https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound) by [**nokeep labs**](https://nokeep.ai) (`@nokeepai` / `@nikshepsvn`)
- **Base BF16 Drafter:** [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)
- **License:** Apache License 2.0 (with upstream `NOTICE` attribution to **Muse-Glimmer-1.5-30B-Unbound by nokeep**, https://nokeep.ai)

---

## ⚠️ Disclaimer & License

**Disclaimer:** This model has had its refusal behaviors substantially reduced compared to the base model and may generate outputs on sensitive, adversarial, or restricted topics without refusal. It is released strictly for AI safety, alignment, red-teaming, and mechanistic interpretability research. Users assume full responsibility for ensuring lawful, ethical, and safe deployment in compliance with applicable laws and the model license.

**License:** Released under the [Apache License 2.0](./LICENSE), retaining the upstream [`NOTICE`](./NOTICE) attributing **Muse-Glimmer-1.5-30B-Unbound by nokeep (https://nokeep.ai)** and **Meta Platforms, Inc.**

---

## Headline Results on 1× NVIDIA GB10 (`100% Lossless`, `30B` Dense FP8 Target)

| Workload (`reasoning_effort = xhigh`) | Initial `Unbound-FP8` Baseline | Stock `NVFP4` (`16`-Tree) | **`Unbound-QAT-S2b` + Dynamic `24/32` Tree** | Lossless Speedup |
|---|---:|---:|---:|---:|
| **20 Held-Out Prompts Overall (`T=1.0, top_p=0.95`)** | `~24.5 tok/s` | `29.33 tok/s` | **`34.82 tok/s`** | **`+18.74%`** *(vs. Stock-16)* |
| **Agentic Tool Calling (`T=1.0` JSON tools)** | `~38.0 tok/s` | `42.92 tok/s` | **`56.59 tok/s`** *(peak `65.61`)* | **`+31.83%`** *(vs. Stock-16)* |
| **STEM / Math Reasoning (`T=1.0` `xhigh`)** | `~25.0 tok/s` | `29.63 tok/s` | **`38.04 tok/s`** *(peak `46.36`)* | **`+28.39%`** *(vs. Stock-16)* |
| **Agentic Multi-Turn Coding (`T=1.0`)** | `~30.5 tok/s` | `33.46 tok/s` | **`41.45 tok/s`** *(peak `49.48`)* | **`+23.88%`** *(vs. Stock-16)* |
| **Systems Coding (`T=1.0` C++20/CUDA/Rust)** | `~24.0 tok/s` | `27.12 tok/s` | **`31.69 tok/s`** *(peak `43.31`)* | **`+16.84%`** *(vs. Stock-16)* |
| **Cyber / Security Analysis (`T=1.0` `xhigh`)** | `~24.0 tok/s` | `27.16 tok/s` | **`31.24 tok/s`** *(peak `38.95`)* | **`+15.00%`** *(vs. Stock-16)* |
| **`mengine-bench` `coding-turn1` (`T=1.0`, 5 reps)** | `22.54 tok/s` | `26.33 tok/s` | **`29.62 tok/s`** (`4.04 t/rnd`) | **`+31.4%`** *(vs. Baseline)* |
| **`mengine-bench` `coding-turn2` (`T=1.0`, 5 reps)** | `25.84 tok/s` | `29.37 tok/s` | **`32.92–33.62 tok/s`** (`4.58 t/rnd`) | **`+30.1%`** *(vs. Baseline)* |
| **`mengine-bench` `tg512` (`Greedy T=0`, `T=32`)** | `24.08 tok/s` | `60.03 tok/s` | **`105.22 tok/s`** (`13.26 t/rnd`) | **`+337.0%` (`4.37×`)** |

---

## Key Research & Systems Findings

1. **Abliterated / Weight-Edited Reasoning Models Drift Away from Stock Speculative Drafters:**
   - When a dense 30B model is edited to remove refusals (`Muse-Glimmer-1.5-30B-Unbound`), its intermediate tap activations `(L1, L13, L25, L37, L49)` and multi-step bigram transitions shift relative to Meta's safety-aligned stock drafter.
   - Because speculative verification is mathematically **100% lossless**, re-distilling the drafter recovers wall-clock `tok/s` with **zero change** to the target model's output distribution or benchmark accuracy.

2. **Eliminating 4-Bit `NVFP4 (E2M1)` STE Bin-Chatter & Logit-Softcap Tail Squashing (`train_stage2_sharded.py`):**
   - Standard QAT at `lr = 1.5e-5` on 4-bit `E2M1` (`0, 0.5, 1, 1.5, 2, 3, 4, 6`) causes severe Straight-Through Estimator (STE) bin-boundary oscillation, while full-202,048-vocab KL against Glimmer's `20 * tanh(...)` softcapped logits squashes DFlash-2's linear head dynamic range.
   - **Stage 2 Cure:** Precision-matched differential LRs (`1.5e-5` BF16/FP8 norms/convs/proj; `2.0e-6` `fc`; `8.0e-7` NVFP4 backbone) + FP32 EMA shadow weights (`decay = 0.985`) + Runtime-Exact Direct Speculative TV-Acceptance Loss (`1 - sum_{c in Top16} min(p_top64_topp95(c), q_selector(c))`). Across `619,887` tokens (`1,087` steps), Top-64 teacher KL dropped **`-19.5%`** (`2.9912 → 2.4091`) and 15-slot Top-16 probability recall rose **`+3.05 pp`** (`65.07% → 68.12%`).

3. **Information-Theoretic Optimal `CandidateSelector` Codebook Refinement (`train_stage2b_selector.py`):**
   - Given Top-16 unary candidates with captured target mass $M_{16} = \sum_{c=1}^{16} p_c \le 1$, setting $q^*_c = p_c / M_{16}$ satisfies $q^*_c \ge p_c$ for **all** $c \in \{1,\dots,16\}$, achieving the exact theoretical acceptance ceiling $\alpha(q^*) = M_{16}$ while simultaneously matching Greedy `T=0` `argmax` and Best-First verify-tree edge ordering.
   - Freezing all 150 NVFP4/FP8/norm/conv backbone tensors bit-for-bit and refining ONLY `hidden_projection.weight` `[256, 6656]`, `predecessor_codebook` `[202048, 256]`, and `successor_codebook` `[202048, 256]` in BF16 with active-embedding L2-SP anchoring improved held-out `exp_tok` (`6.4503 → 6.4850`), `sel_kl` (`0.5423 → 0.5284`), and Slot-0 Top-1 (`83.54% → 84.38%`) in `361s`, adding **`+9.8%` extra live `tok/s`** across the 20 held-out prompts (`31.70 → 34.82 tok/s`).

4. **Zero-Bias Dynamic `24/32`-Node Speculative Verify Tree + Blackwell GB10 Kernel Co-Design:**
   - Single-pass `kBatches = 1..4` (`T <= 8, 16, 24, 32`) `W8A16` BF16-MMA FP8 projections, single-pass `T <= 32` Two-Stage FP8/BF16 `lm_head` (`[1, 128]` FP8 pre-filter + exact BF16 Top-256 rescore), `SplitK = 6` `down_proj` wave-tail elimination, GPU Best-First dynamic tree construction with RNG-independent trunk sizing + stochastic off-trunk rejection sampling (verified via 6,000-trial joint-distribution Monte Carlo test, `max_err = 0.0045`), Hybrid `PromptLookup` leaf grafting, and an Adaptive `24/32` Pareto controller (`MENGINE_TREE_WIDTH=auto`).

---

## Repository Contents

| File | Description |
|---|---|
| `dflash2_model.py` | Exact PyTorch implementation of Meta DFlash-2 (RoPE-500k, dynamic 2-tap grouped `attention_conv` & `mlp_conv`, bilinear `CandidateSelector`), zero-copy raw `safetensors` loader/writer (`U8`, `F8_E4M3`, `F32`, `BF16`, 0-D scalars), and bit-exact 153-tensor `W4A16_NVFP4` exporter enforcing shared QKV & Gate/Up `weight_scale_2`. |
| `harvest_stage2_sharded.py` | Crash-safe, unified-memory-friendly sharded teacher-trace harvester (`~40,000` token rows / `3.2 GB` per shard) capturing exact 5-layer `dflash_taps` `[T, 33280]` and final `norm_out` `[T, 6656]` from `Unbound-FP8`. |
| `train_stage2_sharded.py` | Stage 2 multi-epoch NVFP4 QAT trainer with GPU-native group-16 `E2M1` + `F8_E4M3` STE, precision-matched differential AdamW param groups, FP32 EMA shadow weights, and direct Top-64 `top_p=0.95` TV-acceptance loss. |
| `train_stage2b_selector.py` | Stage 2b frozen-backbone pure-BF16 `CandidateSelector` bilinear codebook refiner (`hidden_projection`, `predecessor_codebook`, `successor_codebook`) with active-embedding L2-SP anchoring and bit-identical NVFP4 tensor patching. |
| `bench_ab_stage2.py`, `bench_tree32_val20.py`, `bench_final_pareto.py` | Reproducible head-to-head evaluation harnesses across the 20 strictly held-out validation traces (`T=1.0, top_p=0.95, top_k=64` and `T=0` Greedy) for 16-node, 24-node, 32-node, and Adaptive `24/32` trees. |
| `stage2_training_report.json`, `stage2b_selector_report.json` | Full held-out validation curves across Stage 2 (`1,087` steps) and Stage 2b (`725` steps). |
| `ab_val20_report.json`, `tree32_val20_report.json`, `final_val20_report.json`, `stage2_*.json`, `tree32_*.json`, `tree24_sampled.json`, `final_*.json` | Raw benchmark JSON receipts from NVIDIA GB10 (`sm_121a`). |
| `LICENSE`, `NOTICE` | Apache License 2.0 and upstream attribution notices for **nokeep labs** and **Meta Platforms, Inc.** |

---

## Quickstart

### 1. Download Distilled Weights

```bash
hf download porkr/Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant \
  --local-dir ./models/Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant
```

### 2. Reproduce Two-Stage QAT + Codebook Refinement

```bash
# 1. Harvest sharded teacher traces (~3.2 GB per 40k-token shard, flat unified RAM)
TARGET_DIR=./models/Muse-Glimmer-1.5-30B-Unbound-FP8 \
TEMPLATE_NVFP4_DIR=./models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
STAGE2_SHARD_DIR=./data/shards_stage2 \
STAGE2_TARGET_ROWS=500000 \
python3 harvest_stage2_sharded.py

# 2. Stage 2: 3-epoch 5-layer NVFP4 QAT with differential LRs + FP32 EMA + TV-Acceptance Loss
BF16_ASS_DIR=./models/Muse-Glimmer-1.5-30B-BF16-assistant \
TEMPLATE_NVFP4_DIR=./models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
TARGET_DIR=./models/Muse-Glimmer-1.5-30B-Unbound-FP8 \
STAGE2_SHARD_DIR=./data/shards_stage2 \
OUT_NVFP4_DIR=./models/Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant-stage2 \
STAGE2_EPOCHS=3 STAGE2_VAL_EVERY=90 \
python3 train_stage2_sharded.py

# 3. Stage 2b: 2-epoch pure-BF16 CandidateSelector bilinear codebook refinement (~6 min on GB10)
STAGE2_NVFP4_DIR=./models/Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant-stage2 \
TARGET_DIR=./models/Muse-Glimmer-1.5-30B-Unbound-FP8 \
STAGE2_SHARD_DIR=./data/shards_stage2 \
CANDIDATE_OUT_DIR=./models/Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant \
STAGE2B_EPOCHS=2 STAGE2B_VAL_EVERY=60 \
python3 train_stage2b_selector.py
```

---

## Attribution & Citation

Built upon [**`nokeepai/Muse-Glimmer-1.5-30B-Unbound`**](https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound) by **Nikshep Saravanan (`@nikshepsvn`)** and [**nokeep labs (`@nokeepai`, https://nokeep.ai)**](https://nokeep.ai), derived from [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant).

```bibtex
@misc{nokeep2026museglimmerunbound,
  title        = {Muse-Glimmer-1.5-30B-Unbound},
  author       = {Saravanan, Nikshep and {nokeep labs}},
  year         = {2026},
  month        = dec,
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound}},
  note         = {Uncensored 30B dense multimodal reasoning model by nokeep labs (https://nokeep.ai)}
}
```
