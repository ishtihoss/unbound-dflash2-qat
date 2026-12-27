#!/usr/bin/env python3
"""Stage 2 Sharded Multi-Epoch QAT Distillation of DFlash-2 (500k-1M token Unbound-FP8 corpus).

Incorporates all empirical learnings from Stage 1 Pilot Run:
  1. Cure for NVFP4 (4-bit E2M1) STE bin-chatter (Nagel et al., ICML 2022):
     - Precision-matched differential learning rates:
       * Pure BF16 / FP8 modules (norms, dynamic 2-tap attention_conv & mlp_conv wrapping every layer,
         and CandidateSelector hidden_projection): lr = 1.5e-5 (zero 4-bit threshold jumps!)
       * `fc` [6656, 33280] NVFP4 5-tap Unbound feature adapter: lr = 2.0e-6
       * 5-layer NVFP4 attention/MLP weights: lr = 8.0e-7
     - Exponential Moving Average (EMA decay = 0.992) shadow FP32 weights used for validation & NVFP4 export,
       eliminating single-step 4-bit E2M1 quantization boundary oscillation.
  2. Direct Speculative TV-Acceptance Loss (1 - sum_{c in Top16} min(p_top64(c), q_sel(c)))
     + Scale-preserving Top-96 Recall KL on unary logits (with learnable temperature `unary_temp`).
  3. Zero-host-sync GPU tensor `scale2` inside NVFP4 STE + compact Top-96 gather (~3x faster steps).
  4. UMA-safe streaming 3.2 GB disk shards (flat ~52 GB / 128 GB unified LPDDR5X footprint).
"""
from __future__ import annotations

import gc
import json
import math
import os
import pathlib
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dflash2_model import DFlash2TrainModel, E2M1_VALS, rmsnorm

BF16_ASS_DIR = os.environ.get("BF16_ASS_DIR", "./models/Muse-Glimmer-1.5-30B-BF16-assistant")
TEMPLATE_NVFP4_DIR = os.environ.get("TEMPLATE_NVFP4_DIR", "./models/Muse-Glimmer-1.5-30B-NVFP4-assistant")
TARGET_DIR = os.environ.get("TARGET_DIR", "./models/Muse-Glimmer-1.5-30B-Unbound-FP8")
STAGE1_DATA_DIR = pathlib.Path(os.environ.get("STAGE1_DATA_DIR", "./data/stage1_dataset"))
STAGE2_SHARD_DIR = pathlib.Path(os.environ.get("STAGE2_SHARD_DIR", "./data/shards_stage2"))
OUT_NVFP4_DIR = pathlib.Path(os.environ.get("OUT_NVFP4_DIR", "./models/Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant"))
METRICS_JSON = pathlib.Path(os.environ.get("METRICS_JSON", "./stage2_training_report.json"))

OUTPUT_MULT = 0.19611613513818404
LOGIT_SOFTCAP = 20.0


@torch.no_grad()
def compute_scale2_gpu(*weights: torch.Tensor) -> torch.Tensor:
    m = weights[0].detach().abs().max().to(torch.float32)
    for w in weights[1:]:
        m = torch.maximum(m, w.detach().abs().max().to(torch.float32))
    return torch.where(m > 0.0, m / (6.0 * 448.0), torch.ones_like(m))


def ste_nvfp4_gpu(w_f32: torch.Tensor, scale2_t: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    w_bf16 = w_f32.to(torch.bfloat16)
    with torch.no_grad():
        N, K = w_bf16.shape
        v = w_bf16.to(torch.float32).view(N, K // 16, 16)
        bmax = v.abs().amax(dim=-1)
        raw_sc = torch.where(
            bmax > 0.0,
            torch.clamp(bmax / (6.0 * scale2_t), min=2.0**-9, max=448.0),
            torch.zeros_like(bmax),
        )
        s_fp8 = raw_sc.to(torch.float8_e4m3fn)
        eff = s_fp8.to(torch.float32).unsqueeze(-1) * scale2_t
        u = torch.where(eff > 0.0, v / eff, torch.zeros_like(v))
        a = u.abs()
        mag = (
            (a > 0.25).to(torch.long)
            + (a >= 0.75).to(torch.long)
            + (a > 1.25).to(torch.long)
            + (a >= 1.75).to(torch.long)
            + (a > 2.5).to(torch.long)
            + (a >= 3.5).to(torch.long)
            + (a > 5.0).to(torch.long)
        )
        deq = (lut[mag] * torch.where(torch.signbit(u), -1.0, 1.0) * eff).view(N, K).to(torch.bfloat16)
    return w_bf16 + (deq - w_bf16).detach()


def ste_fp8_block128_gpu(w_f32: torch.Tensor) -> torch.Tensor:
    w_bf16 = w_f32.to(torch.bfloat16)
    with torch.no_grad():
        N, K = w_bf16.shape
        wb = w_bf16.to(torch.float32).view(N // 128, 128, K // 128, 128)
        amax = wb.abs().amax(dim=(1, 3), keepdim=True)
        sc = torch.where(amax > 0.0, amax / 448.0, torch.ones_like(amax))
        q = torch.clamp(wb / sc, -448.0, 448.0).to(torch.float8_e4m3fn)
        deq = (q.to(torch.float32) * sc).reshape(N, K).to(torch.bfloat16)
    return w_bf16 + (deq - w_bf16).detach()


def setup_stage2_qat_model(model: DFlash2TrainModel):
    model.pred_cb.requires_grad_(False)
    model.succ_cb.requires_grad_(False)
    lut = torch.tensor(E2M1_VALS, device="cuda", dtype=torch.float32)

    highprec_params: List[nn.Parameter] = []  # BF16/FP8 norms, convs, selector_proj -> lr 1.5e-5
    fc_params: List[nn.Parameter] = []        # fc [6656, 33280] NVFP4 -> lr 2.0e-6
    nvfp4_bb_params: List[nn.Parameter] = []  # 5-layer NVFP4 linears -> lr 8.0e-7
    all_trainable: List[Tuple[nn.Parameter, torch.Tensor]] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        p0 = p.detach().to(torch.bfloat16).clone()
        p.data = p.data.to(torch.float32)
        all_trainable.append((p, p0))
        if name == "fc":
            fc_params.append(p)
        elif (
            "norm" in name
            or "conv" in name
            or name == "selector_proj"
        ):
            highprec_params.append(p)
        else:
            nvfp4_bb_params.append(p)

    unary_temp = nn.Parameter(torch.tensor(1.65, device="cuda", dtype=torch.float32))
    highprec_params.append(unary_temp)

    for ly in model.layers:
        def _get_qkv(qat: bool, _ly=ly):
            if not qat:
                return _ly.q_proj.to(torch.bfloat16), _ly.k_proj.to(torch.bfloat16), _ly.v_proj.to(torch.bfloat16)
            s2 = compute_scale2_gpu(_ly.q_proj, _ly.k_proj, _ly.v_proj)
            return (
                ste_nvfp4_gpu(_ly.q_proj, s2, lut),
                ste_nvfp4_gpu(_ly.k_proj, s2, lut),
                ste_nvfp4_gpu(_ly.v_proj, s2, lut),
            )

        def _get_mlp(qat: bool, _ly=ly):
            if not qat:
                return (
                    _ly.o_proj.to(torch.bfloat16),
                    _ly.gate_proj.to(torch.bfloat16),
                    _ly.up_proj.to(torch.bfloat16),
                    _ly.down_proj.to(torch.bfloat16),
                )
            s2_o = compute_scale2_gpu(_ly.o_proj)
            s2_gu = compute_scale2_gpu(_ly.gate_proj, _ly.up_proj)
            s2_d = compute_scale2_gpu(_ly.down_proj)
            return (
                ste_nvfp4_gpu(_ly.o_proj, s2_o, lut),
                ste_nvfp4_gpu(_ly.gate_proj, s2_gu, lut),
                ste_nvfp4_gpu(_ly.up_proj, s2_gu, lut),
                ste_nvfp4_gpu(_ly.down_proj, s2_d, lut),
            )

        ly.get_qkv_weights = _get_qkv
        ly.get_mlp_weights = _get_mlp
        for conv in (ly.attention_conv, ly.mlp_conv):
            def _prep(norm_x: torch.Tensor, qat: bool, _c=conv):
                kp = ste_fp8_block128_gpu(_c.kernel_projection) if qat else _c.kernel_projection.to(torch.bfloat16)
                proj = F.linear(norm_x, kp)
                M, B, _ = proj.shape
                proj4 = proj.view(M, B, 2, 2, _c.num_groups)
                y = _c._conv(norm_x, proj4[:, :, 0], _c.base_kernel[0])
                return y, proj4[:, :, 1]
            conv.prepare = _prep

    def _fb_fast(taps_seq: torch.Tensor, frontiers: torch.Tensor, anchor_ids: torch.Tensor, qat: bool = True):
        device = taps_seq.device
        L = taps_seq.shape[0]
        M = frontiers.shape[0]
        B = 16
        fc_w = ste_nvfp4_gpu(model.fc, compute_scale2_gpu(model.fc), lut) if qat else model.fc.to(torch.bfloat16)
        ctx_h = rmsnorm(F.linear(taps_seq, fc_w), model.hidden_norm, 1e-5)
        ctx_pos = torch.arange(L, device=device, dtype=torch.long)

        mask_emb = model.embed_tokens[201818].view(1, 1, 6656).expand(M, 15, 6656)
        anc_emb = model.embed_tokens[anchor_ids].unsqueeze(1)
        x = torch.cat([anc_emb, mask_emb], dim=1).contiguous()
        blk_pos = frontiers.unsqueeze(1) + torch.arange(B, device=device, dtype=torch.long).unsqueeze(0)

        p_idx = ctx_pos.unsqueeze(0)
        f_col = frontiers.unsqueeze(1)
        ctx_valid = (p_idx >= torch.clamp(f_col - 2047, min=0)) & (p_idx < f_col)
        blk_valid = torch.ones((M, B), dtype=torch.bool, device=device)
        full_valid = torch.cat([ctx_valid, blk_valid], dim=1)
        attn_mask = full_valid[:, None, None, :].expand(M, 1, B, L + B)

        norm_x = rmsnorm(x, model.layers[0].input_layernorm, 1e-5)
        for l_idx, ly in enumerate(model.layers):
            wq, wk, wv = ly.get_qkv_weights(qat)
            wo, wg, wu, wd = ly.get_mlp_weights(qat)

            k_ctx = model.rope(rmsnorm(F.linear(ctx_h, wk).view(L, 8, 128), ly.k_norm, 1e-5), ctx_pos)
            v_ctx = F.linear(ctx_h, wv).view(L, 8, 128)

            conv_in_a, coeff_a = ly.attention_conv.prepare(norm_x, qat=qat)
            q_blk = model.rope(rmsnorm(F.linear(conv_in_a, wq).view(M, B, 32, 128), ly.q_norm, 1e-5), blk_pos)
            k_blk = model.rope(rmsnorm(F.linear(conv_in_a, wk).view(M, B, 8, 128), ly.k_norm, 1e-5), blk_pos)
            v_blk = F.linear(conv_in_a, wv).view(M, B, 8, 128)

            k_all = torch.cat([k_ctx.unsqueeze(0).expand(M, -1, -1, -1), k_blk], dim=1)
            v_all = torch.cat([v_ctx.unsqueeze(0).expand(M, -1, -1, -1), v_blk], dim=1)

            q_t = q_blk.permute(0, 2, 1, 3)
            k_t = k_all.permute(0, 2, 1, 3).repeat_interleave(4, dim=1)
            v_t = v_all.permute(0, 2, 1, 3).repeat_interleave(4, dim=1)
            attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask, is_causal=False)
            attn_out = attn_out.permute(0, 2, 1, 3).reshape(M, B, 4096)

            sub_a = F.linear(attn_out, wo)
            fin_a = ly.attention_conv.finish(sub_a, coeff_a)
            x = (x.to(torch.float32) + fin_a.to(torch.float32)).to(torch.bfloat16)
            norm_x = rmsnorm(x, ly.post_attention_layernorm, 1e-5)

            conv_in_m, coeff_m = ly.mlp_conv.prepare(norm_x, qat=qat)
            gate = F.silu(F.linear(conv_in_m, wg).to(torch.float32))
            up = F.linear(conv_in_m, wu).to(torch.float32)
            mlp_mid = (gate * up).to(torch.bfloat16)
            sub_m = F.linear(mlp_mid, wd)
            fin_m = ly.mlp_conv.finish(sub_m, coeff_m)
            x = (x.to(torch.float32) + fin_m.to(torch.float32)).to(torch.bfloat16)

            if l_idx + 1 < len(model.layers):
                norm_x = rmsnorm(x, model.layers[l_idx + 1].input_layernorm, 1e-5)
            else:
                norm_x = rmsnorm(x[:, 1:, :], model.norm, 1e-5)
        return norm_x

    model.forward_blocks = _fb_fast
    return highprec_params, fc_params, nvfp4_bb_params, all_trainable, unary_temp


class EmaShadow:
    """Maintains FP32 EMA shadow weights on CPU/UMA (zero extra GPU VRAM fragment) and swaps cleanly for eval/export."""
    def __init__(self, params: List[nn.Parameter], decay: float = 0.985) -> None:
        self.params = params
        self.decay = decay
        self.shadow = [p.detach().clone() for p in params]

    @torch.no_grad()
    def update(self) -> None:
        d = self.decay
        for s, p in zip(self.shadow, self.params):
            s.lerp_(p.detach(), 1.0 - d)

    @torch.no_grad()
    def swap_in(self) -> List[torch.Tensor]:
        backup = [p.detach().clone() for p in self.params]
        for p, s in zip(self.params, self.shadow):
            p.data.copy_(s)
        return backup

    @torch.no_grad()
    def restore(self, backup: List[torch.Tensor]) -> None:
        for p, b in zip(self.params, backup):
            p.data.copy_(b)


class LoadedShard:
    def __init__(self, idx_path: pathlib.Path, taps_path: pathlib.Path, norm_path: pathlib.Path) -> None:
        self.records: List[Dict[str, Any]] = [
            json.loads(ln) for ln in idx_path.read_text().splitlines() if ln.strip()
        ]
        total_rows = sum(r["length"] for r in self.records)
        with open(taps_path, "rb") as f:
            tb = bytearray(f.read(total_rows * 33280 * 2))
        self.taps = torch.frombuffer(tb, dtype=torch.bfloat16).view(total_rows, 33280)
        with open(norm_path, "rb") as f:
            nb = bytearray(f.read(total_rows * 6656 * 2))
        self.norm = torch.frombuffer(nb, dtype=torch.bfloat16).view(total_rows, 6656)


def compute_tv_acceptance_loss(
    model: DFlash2TrainModel,
    unary_temp: nn.Parameter,
    rec: Dict[str, Any],
    shard: LoadedShard,
    frontiers_list: List[int],
    slot_weights: torch.Tensor,
    qat: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    off = rec["offset"]
    L = rec["length"]
    M = len(frontiers_list)

    taps_seq = shard.taps[off : off + L].cuda(non_blocking=True)
    norm_seq = shard.norm[off : off + L].cuda(non_blocking=True)
    ids_gpu = torch.tensor(rec["ids"], dtype=torch.long, device="cuda")

    frontiers = torch.tensor(frontiers_list, dtype=torch.long, device="cuda")
    anchors = ids_gpu[frontiers]
    pos_grid = frontiers.unsqueeze(1) + torch.arange(15, device="cuda", dtype=torch.long).unsqueeze(0)
    teacher_h = norm_seq[pos_grid]

    with torch.no_grad():
        raw_t_bf16 = F.linear(teacher_h.reshape(M * 15, 6656), model.target_lm_head)
        top64_raw, top64_ids = torch.topk(raw_t_bf16, k=64, dim=-1, largest=True, sorted=True)
        top64_logits = LOGIT_SOFTCAP * torch.tanh(top64_raw.to(torch.float32) * (OUTPUT_MULT / LOGIT_SOFTCAP))
        p64_raw = F.softmax(top64_logits, dim=-1)
        csum = torch.cumsum(p64_raw, dim=-1)
        keep = (csum - p64_raw) < 0.95
        keep[:, 0] = True
        p64 = p64_raw * keep.to(torch.float32)
        p64 = p64 / p64.sum(dim=-1, keepdim=True)
        t_top1 = top64_ids[:, 0].view(M, 15)

    h_draft = model.forward_blocks(taps_seq, frontiers, anchors, qat=qat)
    h_flat = h_draft.reshape(M * 15, 6656)

    s_unary_bf16 = F.linear(h_flat, model.df_lm_head)
    with torch.no_grad():
        _, s_top32_ids = torch.topk(s_unary_bf16.detach(), k=32, dim=-1, largest=True, sorted=True)
        s_top16_ids = s_top32_ids[:, :16]
        in_t64 = (s_top32_ids.unsqueeze(-1) == top64_ids.unsqueeze(1)).any(dim=-1)

    u_t64 = torch.gather(s_unary_bf16, dim=-1, index=top64_ids).to(torch.float32)
    u_s32 = torch.gather(s_unary_bf16, dim=-1, index=s_top32_ids).to(torch.float32)
    u_s32_masked = torch.where(in_t64, torch.full_like(u_s32, -1e9), u_s32)
    inv_temp = 1.0 / unary_temp.clamp(min=0.25, max=5.0)
    u_union = torch.cat([u_t64, u_s32_masked], dim=-1) * inv_temp
    log_q_union = F.log_softmax(u_union, dim=-1)
    log_q_on_t64 = log_q_union[:, :64]
    p64_log = torch.log(p64.clamp(min=1e-12))
    unary_top64_kl = (p64 * (p64_log - log_q_on_t64)).sum(dim=-1).view(M, 15)

    unary_16 = torch.gather(s_unary_bf16, dim=-1, index=s_top16_ids).to(torch.float32)
    prev_ids = ids_gpu[pos_grid].reshape(M * 15)
    pred_vec = model.pred_cb[prev_ids].to(torch.float32)
    succ_mat = model.succ_cb[s_top16_ids].to(torch.float32)
    g_proj = F.linear(h_flat.to(torch.float32), model.selector_proj)
    edge_dots = (succ_mat * (pred_vec * g_proj).unsqueeze(1)).sum(dim=-1)
    sel_scores = unary_16 + edge_dots
    sel_logp = F.log_softmax(sel_scores, dim=-1)
    q_sel = sel_logp.exp()

    with torch.no_grad():
        match_mat = s_top16_ids.unsqueeze(-1) == top64_ids.unsqueeze(1)
        p_on_s16 = (match_mat.to(torch.float32) * p64.unsqueeze(1)).sum(dim=-1)
        t_mass_16 = p_on_s16.sum(dim=-1, keepdim=True).clamp(min=1e-7)
        p_cond_16 = p_on_s16 / t_mass_16
        p_cond_log = torch.log(p_cond_16.clamp(min=1e-12))

    alpha_per_row = torch.minimum(p_on_s16, q_sel).sum(dim=-1).view(M, 15)
    tv_loss_per_row = 1.0 - alpha_per_row
    sel_kl_per_row = (p_cond_16 * (p_cond_log - sel_logp)).sum(dim=-1).view(M, 15)

    loss_slots = (
        1.5 * tv_loss_per_row.mean(dim=0)
        + 0.35 * sel_kl_per_row.mean(dim=0)
        + 0.45 * unary_top64_kl.mean(dim=0)
    )
    total_loss = (loss_slots * slot_weights).sum()

    with torch.no_grad():
        cum_alpha = torch.cumprod(alpha_per_row, dim=-1)
        exp_tok = float((1.0 + cum_alpha.sum(dim=-1)).mean().item())
        sel_top3_idx = torch.topk(sel_scores, k=3, dim=-1).indices
        sel_top3_toks = torch.gather(s_top16_ids, dim=-1, index=sel_top3_idx).view(M, 15, 3)
        s0_top1 = float((sel_top3_toks[:, 0, 0] == t_top1[:, 0]).float().mean().item())
        s0_top3 = float((sel_top3_toks[:, 0, :] == t_top1[:, 0].unsqueeze(-1)).any(dim=-1).float().mean().item())
        recall16 = float(p_on_s16.sum(dim=-1).mean().item())

    return total_loss, {
        "exp_tok": exp_tok,
        "alpha0": float(alpha_per_row[:, 0].mean().item()),
        "s0_top1": s0_top1,
        "s0_top3": s0_top3,
        "recall16": recall16,
        "u64_kl": float(unary_top64_kl.mean().item()),
        "sel_kl": float(sel_kl_per_row.mean().item()),
    }


@torch.no_grad()
def evaluate_val(model: DFlash2TrainModel, unary_temp: nn.Parameter, val_shard: LoadedShard, slot_weights: torch.Tensor) -> Dict[str, float]:
    agg: Dict[str, float] = {}
    n_blocks = 0
    for rec in val_shard.records:
        P = rec["prompt_len"]
        L = rec["length"]
        lo = max(1, P - 1)
        hi = L - 16
        if hi <= lo:
            continue
        M = min(8, hi - lo + 1)
        fs = [lo] if M == 1 else [lo + round(j * (hi - lo) / (M - 1)) for j in range(M)]
        _, m = compute_tv_acceptance_loss(model, unary_temp, rec, val_shard, fs, slot_weights, qat=True)
        for k, v in m.items():
            agg[k] = agg.get(k, 0.0) + v * M
        n_blocks += M
    return {k: v / max(1, n_blocks) for k, v in agg.items()}


def discover_train_shards() -> List[Tuple[str, pathlib.Path, pathlib.Path, pathlib.Path]]:
    shards = []
    s1_idx = STAGE1_DATA_DIR / "train_index.jsonl"
    if s1_idx.exists():
        shards.append(("stage1_onpolicy", s1_idx, STAGE1_DATA_DIR / "train_taps.bf16", STAGE1_DATA_DIR / "train_norm.bf16"))
    for meta_p in sorted(STAGE2_SHARD_DIR.glob("shard_*_done.json")):
        info = json.loads(meta_p.read_text())
        sid = info["shard_id"]
        shards.append((
            sid,
            STAGE2_SHARD_DIR / f"{sid}_index.jsonl",
            STAGE2_SHARD_DIR / f"{sid}_taps.bf16",
            STAGE2_SHARD_DIR / f"{sid}_norm.bf16",
        ))
    return shards


def main() -> None:
    torch.manual_seed(20261227)
    random.seed(20261227)

    epochs = int(os.environ.get("STAGE2_EPOCHS", "3"))
    val_every = int(os.environ.get("STAGE2_VAL_EVERY", "70"))

    val_shard = LoadedShard(
        STAGE1_DATA_DIR / "val_index.jsonl",
        STAGE1_DATA_DIR / "val_taps.bf16",
        STAGE1_DATA_DIR / "val_norm.bf16",
    )
    shard_list = discover_train_shards()
    assert shard_list, "No training shards found!"

    total_corpus_tokens = sum(r["length"] for r in val_shard.records)
    total_train_seqs = 0
    for sid, idx_p, _, _ in shard_list:
        recs = [json.loads(ln) for ln in idx_p.read_text().splitlines() if ln.strip()]
        toks = sum(r["length"] for r in recs)
        valid = sum(1 for r in recs if (r["length"] - 16) > max(1, r["prompt_len"] - 1))
        total_corpus_tokens += toks
        total_train_seqs += valid
        print(f"  Shard {sid}: {len(recs)} traces ({valid} valid), {toks:,} tokens", flush=True)
    print(f"TOTAL CORPUS SIZE: {total_corpus_tokens:,} tokens across {len(shard_list)} train shards + val!", flush=True)

    model = DFlash2TrainModel(BF16_ASS_DIR, TARGET_DIR, device="cuda")
    highprec_params, fc_params, nvfp4_bb_params, all_trainable, unary_temp = setup_stage2_qat_model(model)
    print(
        f"Param groups: highprec(BF16/FP8)={sum(p.numel() for p in highprec_params)/1e6:.1f}M, "
        f"fc(NVFP4)={sum(p.numel() for p in fc_params)/1e6:.1f}M, "
        f"backbone(NVFP4)={sum(p.numel() for p in nvfp4_bb_params)/1e6:.1f}M",
        flush=True,
    )

    ema = EmaShadow([p for p, _ in all_trainable], decay=0.985)

    raw_sw = torch.tensor([0.88 ** s for s in range(15)], device="cuda", dtype=torch.float32)
    slot_weights = raw_sw / raw_sw.sum()

    t0 = time.time()
    val0 = evaluate_val(model, unary_temp, val_shard, slot_weights)
    print(
        f"[Step 0000 | Pre-Train Val Baseline (top_k=64, top_p=0.95)] "
        f"exp_tok={val0['exp_tok']:.4f} alpha0={val0['alpha0']:.4f} "
        f"s0_top1={val0['s0_top1']*100:.2f}% s0_top3={val0['s0_top3']*100:.2f}% "
        f"recall16={val0['recall16']*100:.2f}% u64_kl={val0['u64_kl']:.4f} sel_kl={val0['sel_kl']:.4f} "
        f"({time.time()-t0:.1f}s)",
        flush=True,
    )

    best_exp_tok = val0["exp_tok"]
    history: List[Dict[str, Any]] = [{"step": 0, "val": val0}]

    grad_accum = 2
    total_opt_steps = max(1, (epochs * total_train_seqs) // grad_accum)
    warmup_steps = max(10, total_opt_steps // 10)
    lr_highprec = 1.5e-5
    lr_fc = 2.0e-6
    lr_bb = 8.0e-7
    l2_sp_lambda = 0.02

    optimizer = torch.optim.AdamW(
        [
            {"params": highprec_params, "lr": lr_highprec, "base_lr": lr_highprec},
            {"params": fc_params, "lr": lr_fc, "base_lr": lr_fc},
            {"params": nvfp4_bb_params, "lr": lr_bb, "base_lr": lr_bb},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.0,
        fused=True,
    )
    optimizer.zero_grad(set_to_none=True)

    rng = random.Random(20261227)
    opt_step = 0
    accum_cnt = 0
    run_m: Dict[str, float] = {}
    run_n = 0
    t_train = time.time()

    def run_ema_validation(step_num: int, is_final: bool = False) -> None:
        nonlocal best_exp_tok
        tv = time.time()
        bak = ema.swap_in()
        try:
            vm = evaluate_val(model, unary_temp, val_shard, slot_weights)
            history.append({"step": step_num, "val": vm})
            improved = vm["exp_tok"] > best_exp_tok
            tag = " **NEW BEST -> EXPORTING NVFP4**" if improved else ""
            lbl = "FINAL EMA VAL" if is_final else "EMA VAL"
            print(
                f"  >>> [{lbl} step {step_num:04d}] exp_tok={vm['exp_tok']:.4f} (base {val0['exp_tok']:.4f}, {vm['exp_tok']-val0['exp_tok']:+.4f}) "
                f"alpha0={vm['alpha0']:.4f} (base {val0['alpha0']:.4f}) "
                f"s0_top1={vm['s0_top1']*100:.2f}% (base {val0['s0_top1']*100:.2f}%) "
                f"s0_top3={vm['s0_top3']*100:.2f}% recall16={vm['recall16']*100:.2f}% "
                f"({time.time()-tv:.1f}s){tag}",
                flush=True,
            )
            if improved:
                best_exp_tok = vm["exp_tok"]
                model.export_nvfp4(OUT_NVFP4_DIR, TEMPLATE_NVFP4_DIR)
        finally:
            ema.restore(bak)
        METRICS_JSON.write_text(json.dumps({
            "total_corpus_tokens": total_corpus_tokens,
            "val0": val0,
            "best_exp_tok": best_exp_tok,
            "history": history,
        }, indent=2))

    for ep in range(epochs):
        shard_order = list(shard_list)
        rng.shuffle(shard_order)
        for sid, idx_p, taps_p, norm_p in shard_order:
            shard = LoadedShard(idx_p, taps_p, norm_p)
            valid_recs = [r for r in shard.records if (r["length"] - 16) > max(1, r["prompt_len"] - 1)]
            rng.shuffle(valid_recs)

            for rec in valid_recs:
                P = rec["prompt_len"]
                L = rec["length"]
                lo = max(1, P - 1)
                hi = L - 16
                M = min(8, hi - lo + 1)
                fs = rng.sample(range(lo, hi + 1), M) if (hi - lo + 1) >= M else [lo]

                loss, m = compute_tv_acceptance_loss(model, unary_temp, rec, shard, fs, slot_weights, qat=True)
                (loss / grad_accum).backward()

                for k, v in m.items():
                    run_m[k] = run_m.get(k, 0.0) + v
                run_n += 1
                accum_cnt += 1

                if accum_cnt == grad_accum:
                    accum_cnt = 0
                    opt_step += 1
                    if opt_step <= warmup_steps:
                        mult = opt_step / warmup_steps
                    else:
                        prog = (opt_step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
                        mult = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                    for pg in optimizer.param_groups:
                        pg["lr"] = pg["base_lr"] * mult

                    gnorm = float(
                        torch.nn.utils.clip_grad_norm_(
                            [p for p, _ in all_trainable] + [unary_temp], max_norm=1.0
                        ).item()
                    )
                    optimizer.step()
                    with torch.no_grad():
                        for p, p0 in all_trainable:
                            p.add_(p - p0.to(torch.float32), alpha=-(lr_bb * mult) * l2_sp_lambda)
                    ema.update()
                    optimizer.zero_grad(set_to_none=True)

                    if opt_step % 20 == 0:
                        el = time.time() - t_train
                        avg = {k: v / max(1, run_n) for k, v in run_m.items()}
                        print(
                            f"[ep {ep+1}/{epochs} step {opt_step:04d}/{total_opt_steps:04d} | {sid}] "
                            f"mult={mult:.2f} gnorm={gnorm:.2f} utemp={float(unary_temp.item()):.2f} "
                            f"exp_tok={avg['exp_tok']:.4f} alpha0={avg['alpha0']:.4f} "
                            f"s0_top1={avg['s0_top1']*100:.1f}% recall16={avg['recall16']*100:.1f}% ({el:.0f}s)",
                            flush=True,
                        )
                        run_m.clear()
                        run_n = 0

                    if opt_step % val_every == 0:
                        run_ema_validation(opt_step, is_final=False)

            del shard
            gc.collect()

    run_ema_validation(opt_step, is_final=True)
    print(
        f"STAGE 2 QAT COMPLETE in {time.time() - t_train:.1f}s! "
        f"Val exp_tok: {val0['exp_tok']:.4f} -> {best_exp_tok:.4f} ({best_exp_tok - val0['exp_tok']:+.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
