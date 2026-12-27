#!/usr/bin/env python3
"""Stage 2b: Lossless Multi-Step CandidateSelector Bilinear Codebook Refinement for DFlash-2.

Mathematical insight:
  Let p_c (c = 1..16) be the target Unbound-FP8 probability on DFlash-2's Top-16 unary candidates,
  with captured mass M_16 = sum_{c=1}^{16} p_c <= 1 (`recall16 = 68.12%` after Stage 2 QAT).
  For ANY selector distribution q_c = softmax(unary_16 + <succ_cb[c], pred_cb[prev] * g_proj>)_c:
      alpha(q) = sum_{c=1}^{16} min(p_c, q_c) <= M_16.
  Setting q*_c = p_c / M_16 (`p_cond_16`) satisfies q*_c >= p_c for ALL c = 1..16 simultaneously,
  achieving the exact information-theoretic acceptance upper bound alpha(q*) = M_16 while also
  matching Greedy T=0 argmax and Best-First Dynamic 32-Node Tree edge ranking!

  Here we:
    1. Load the exact exported `Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant` weights bit-for-bit
       and freeze all 150 NVFP4/FP8/norm/conv backbone tensors under `torch.no_grad()` (guaranteeing
       ZERO drift in `u64_kl` or `recall16` and ~6x faster steps with M=20..24 frontiers/trace).
    2. Refine ONLY the 3 pure-BF16 CandidateSelector tensors (`hidden_projection.weight`,
       `predecessor_codebook`, `successor_codebook`) with active-embedding L2-SP anchoring toward
       Glimmer's pretrained BF16 codebooks so rare tokens never overfit or drift.
    3. Patch ONLY those 3 BF16 tensors into a candidate NVFP4 checkpoint whenever held-out validation
       improves BOTH `exp_tok` and `sel_kl`.
"""
from __future__ import annotations

import gc
import json
import math
import os
import pathlib
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dflash2_model import (
    DTYPE_FROM_ST,
    E2M1_VALS,
    RoPE500k,
    compute_nvfp4_scale2,
    fp8_block128_fake_quant_ste,
    load_safetensors_raw,
    load_sharded_tensor,
    nvfp4_quantize_matrix,
    rmsnorm,
    save_safetensors_raw,
)

STAGE2_NVFP4_DIR = pathlib.Path(
    os.environ.get("STAGE2_NVFP4_DIR", "./models/Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant")
)
TARGET_DIR = pathlib.Path(
    os.environ.get("TARGET_DIR", "./models/Muse-Glimmer-1.5-30B-Unbound-FP8")
)
STAGE1_DATA_DIR = pathlib.Path(
    os.environ.get("STAGE1_DATA_DIR", "./data/stage1_dataset")
)
STAGE2_SHARD_DIR = pathlib.Path(
    os.environ.get("STAGE2_SHARD_DIR", "./data/shards_stage2")
)
CANDIDATE_OUT_DIR = pathlib.Path(
    os.environ.get("CANDIDATE_OUT_DIR", "./models/Muse-Glimmer-1.5-30B-Unbound-NVFP4-assistant-stage2b")
)
METRICS_JSON = pathlib.Path(
    os.environ.get("METRICS_JSON", "./stage2b_selector_report.json")
)

OUTPUT_MULT = 0.19611613513818404
LOGIT_SOFTCAP = 20.0

ST_FROM_TORCH = {v[0]: k for k, v in DTYPE_FROM_ST.items()}


@torch.no_grad()
def dequant_nvfp4_exact(packed_u8: torch.Tensor, scale_fp8: torch.Tensor, scale2_t: torch.Tensor, device: str = "cuda") -> torch.Tensor:
    """Bit-exact inverse of nvfp4_quantize_matrix / mengine W4A16 dequant."""
    p = packed_u8.to(device)
    s8 = scale_fp8.to(device).to(torch.float32)
    s2 = float(scale2_t.item())
    N, K_half = p.shape
    K = K_half * 2
    lo = p & 0x0F
    hi = (p >> 4) & 0x0F
    nib = torch.stack([lo, hi], dim=-1).reshape(N, K // 16, 16)
    sign = torch.where((nib & 0x08) != 0, -1.0, 1.0)
    mag = (nib & 0x07).long()
    lut = torch.tensor(E2M1_VALS, device=device, dtype=torch.float32)
    eff = s8.unsqueeze(-1) * s2
    deq = lut[mag] * sign * eff
    return deq.reshape(N, K).to(torch.bfloat16).contiguous()


@torch.no_grad()
def dequant_fp8_block128_exact(w_bf16: torch.Tensor) -> torch.Tensor:
    return fp8_block128_fake_quant_ste(w_bf16).detach().contiguous()


class FrozenStage2BackboneAndSelector(nn.Module):
    """Exact runtime replica of exported Stage-2 NVFP4 DFlash-2 + trainable BF16 CandidateSelector."""

    def __init__(self, nvfp4_dir: pathlib.Path, target_dir: pathlib.Path, device: str = "cuda") -> None:
        super().__init__()
        self.nvfp4_dir = nvfp4_dir
        self.rope = RoPE500k(128, 500000.0).to(device)

        sd = load_safetensors_raw(nvfp4_dir / "model.safetensors", device="cpu")

        self.register_buffer(
            "fc",
            dequant_nvfp4_exact(sd["fc.weight"], sd["fc.weight_scale"], sd["fc.weight_scale_2"], device),
            persistent=False,
        )
        self.register_buffer("hidden_norm", sd["hidden_norm.weight"].to(device), persistent=False)
        self.register_buffer("norm", sd["norm.weight"].to(device), persistent=False)

        self.layer_bufs: List[Dict[str, torch.Tensor]] = []
        for l in range(5):
            lp = f"layers.{l}"
            d: Dict[str, torch.Tensor] = {
                "in_ln": sd[f"{lp}.input_layernorm.weight"].to(device),
                "post_ln": sd[f"{lp}.post_attention_layernorm.weight"].to(device),
                "q_norm": sd[f"{lp}.self_attn.q_norm.weight"].to(device),
                "k_norm": sd[f"{lp}.self_attn.k_norm.weight"].to(device),
                "q_proj": dequant_nvfp4_exact(
                    sd[f"{lp}.self_attn.q_proj.weight"],
                    sd[f"{lp}.self_attn.q_proj.weight_scale"],
                    sd[f"{lp}.self_attn.q_proj.weight_scale_2"],
                    device,
                ),
                "k_proj": dequant_nvfp4_exact(
                    sd[f"{lp}.self_attn.k_proj.weight"],
                    sd[f"{lp}.self_attn.k_proj.weight_scale"],
                    sd[f"{lp}.self_attn.k_proj.weight_scale_2"],
                    device,
                ),
                "v_proj": dequant_nvfp4_exact(
                    sd[f"{lp}.self_attn.v_proj.weight"],
                    sd[f"{lp}.self_attn.v_proj.weight_scale"],
                    sd[f"{lp}.self_attn.v_proj.weight_scale_2"],
                    device,
                ),
                "o_proj": dequant_nvfp4_exact(
                    sd[f"{lp}.self_attn.o_proj.weight"],
                    sd[f"{lp}.self_attn.o_proj.weight_scale"],
                    sd[f"{lp}.self_attn.o_proj.weight_scale_2"],
                    device,
                ),
                "gate_proj": dequant_nvfp4_exact(
                    sd[f"{lp}.mlp.gate_proj.weight"],
                    sd[f"{lp}.mlp.gate_proj.weight_scale"],
                    sd[f"{lp}.mlp.gate_proj.weight_scale_2"],
                    device,
                ),
                "up_proj": dequant_nvfp4_exact(
                    sd[f"{lp}.mlp.up_proj.weight"],
                    sd[f"{lp}.mlp.up_proj.weight_scale"],
                    sd[f"{lp}.mlp.up_proj.weight_scale_2"],
                    device,
                ),
                "down_proj": dequant_nvfp4_exact(
                    sd[f"{lp}.mlp.down_proj.weight"],
                    sd[f"{lp}.mlp.down_proj.weight_scale"],
                    sd[f"{lp}.mlp.down_proj.weight_scale_2"],
                    device,
                ),
                "aconv_base": sd[f"{lp}.attention_conv.base_kernel"].to(device),
                "aconv_kp": dequant_fp8_block128_exact(
                    sd[f"{lp}.attention_conv.kernel_projection.weight"].to(device)
                ),
                "mconv_base": sd[f"{lp}.mlp_conv.base_kernel"].to(device),
                "mconv_kp": dequant_fp8_block128_exact(
                    sd[f"{lp}.mlp_conv.kernel_projection.weight"].to(device)
                ),
            }
            self.layer_bufs.append(d)

        sp_init = sd["candidate_selector.hidden_projection.weight"].to(device)
        pc_init = sd["candidate_selector.predecessor_codebook"].to(device)
        sc_init = sd["candidate_selector.successor_codebook"].to(device)
        del sd

        self.register_buffer("selector_proj0", sp_init.clone(), persistent=False)
        self.register_buffer("pred_cb0", pc_init.clone(), persistent=False)
        self.register_buffer("succ_cb0", sc_init.clone(), persistent=False)

        self.selector_proj = nn.Parameter(sp_init.to(torch.float32))
        self.pred_cb = nn.Parameter(pc_init.to(torch.float32))
        self.succ_cb = nn.Parameter(sc_init.to(torch.float32))

        embed = load_sharded_tensor(target_dir, "model.language_model.embed_tokens.weight", device=device)
        lm_head = load_sharded_tensor(target_dir, "lm_head.weight", device=device)
        self.register_buffer("embed_tokens", embed, persistent=False)
        self.register_buffer("target_lm_head", lm_head, persistent=False)

        s2_lm = compute_nvfp4_scale2(self.target_lm_head)
        _, _, df_lm_deq = nvfp4_quantize_matrix(self.target_lm_head, s2_lm)
        self.register_buffer("df_lm_head", df_lm_deq, persistent=False)

    @staticmethod
    def _conv(x: torch.Tensor, delta_side: torch.Tensor, base_side: torch.Tensor) -> torch.Tensor:
        M, B, H = x.shape
        xg = x.to(torch.float32).view(M, B, 416, 16)
        bg = base_side.to(torch.float32).view(1, 1, 2, 416, 16)
        dg = delta_side.to(torch.float32).unsqueeze(-1)
        c0 = bg[:, :, 0] + dg[:, :, 0]
        c1 = bg[:, :, 1] + dg[:, :, 1]
        out = c0 * xg
        shifted = torch.zeros_like(xg)
        shifted[:, 1:] = xg[:, :-1]
        out = out + c1 * shifted
        return out.reshape(M, B, H).to(torch.bfloat16)

    @torch.no_grad()
    def forward_frozen_backbone(
        self, taps_seq: torch.Tensor, frontiers: torch.Tensor, anchor_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = taps_seq.device
        L = taps_seq.shape[0]
        M = frontiers.shape[0]
        B = 16

        ctx_h = rmsnorm(F.linear(taps_seq, self.fc), self.hidden_norm, 1e-5)
        ctx_pos = torch.arange(L, device=device, dtype=torch.long)

        mask_emb = self.embed_tokens[201818].view(1, 1, 6656).expand(M, 15, 6656)
        anc_emb = self.embed_tokens[anchor_ids].unsqueeze(1)
        x = torch.cat([anc_emb, mask_emb], dim=1).contiguous()
        blk_pos = frontiers.unsqueeze(1) + torch.arange(B, device=device, dtype=torch.long).unsqueeze(0)

        p_idx = ctx_pos.unsqueeze(0)
        f_col = frontiers.unsqueeze(1)
        ctx_valid = (p_idx >= torch.clamp(f_col - 2047, min=0)) & (p_idx < f_col)
        blk_valid = torch.ones((M, B), dtype=torch.bool, device=device)
        full_valid = torch.cat([ctx_valid, blk_valid], dim=1)
        attn_mask = full_valid[:, None, None, :].expand(M, 1, B, L + B)

        norm_x = rmsnorm(x, self.layer_bufs[0]["in_ln"], 1e-5)
        for l_idx, ly in enumerate(self.layer_bufs):
            k_ctx = self.rope(rmsnorm(F.linear(ctx_h, ly["k_proj"]).view(L, 8, 128), ly["k_norm"], 1e-5), ctx_pos)
            v_ctx = F.linear(ctx_h, ly["v_proj"]).view(L, 8, 128)

            pa = F.linear(norm_x, ly["aconv_kp"]).view(M, B, 2, 2, 416)
            conv_in_a = self._conv(norm_x, pa[:, :, 0], ly["aconv_base"][0])
            coeff_a = pa[:, :, 1]

            q_blk = self.rope(rmsnorm(F.linear(conv_in_a, ly["q_proj"]).view(M, B, 32, 128), ly["q_norm"], 1e-5), blk_pos)
            k_blk = self.rope(rmsnorm(F.linear(conv_in_a, ly["k_proj"]).view(M, B, 8, 128), ly["k_norm"], 1e-5), blk_pos)
            v_blk = F.linear(conv_in_a, ly["v_proj"]).view(M, B, 8, 128)

            k_all = torch.cat([k_ctx.unsqueeze(0).expand(M, -1, -1, -1), k_blk], dim=1)
            v_all = torch.cat([v_ctx.unsqueeze(0).expand(M, -1, -1, -1), v_blk], dim=1)

            q_t = q_blk.permute(0, 2, 1, 3)
            k_t = k_all.permute(0, 2, 1, 3).repeat_interleave(4, dim=1)
            v_t = v_all.permute(0, 2, 1, 3).repeat_interleave(4, dim=1)
            attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask, is_causal=False)
            attn_out = attn_out.permute(0, 2, 1, 3).reshape(M, B, 4096)

            sub_a = F.linear(attn_out, ly["o_proj"])
            fin_a = self._conv(sub_a, coeff_a, ly["aconv_base"][1])
            x = (x.to(torch.float32) + fin_a.to(torch.float32)).to(torch.bfloat16)
            norm_x = rmsnorm(x, ly["post_ln"], 1e-5)

            pm = F.linear(norm_x, ly["mconv_kp"]).view(M, B, 2, 2, 416)
            conv_in_m = self._conv(norm_x, pm[:, :, 0], ly["mconv_base"][0])
            coeff_m = pm[:, :, 1]

            gate = F.silu(F.linear(conv_in_m, ly["gate_proj"]).to(torch.float32))
            up = F.linear(conv_in_m, ly["up_proj"]).to(torch.float32)
            mlp_mid = (gate * up).to(torch.bfloat16)
            sub_m = F.linear(mlp_mid, ly["down_proj"])
            fin_m = self._conv(sub_m, coeff_m, ly["mconv_base"][1])
            x = (x.to(torch.float32) + fin_m.to(torch.float32)).to(torch.bfloat16)

            if l_idx + 1 < 5:
                norm_x = rmsnorm(x, self.layer_bufs[l_idx + 1]["in_ln"], 1e-5)
            else:
                norm_x = rmsnorm(x[:, 1:, :], self.norm, 1e-5)

        h_flat = norm_x.reshape(M * 15, 6656)
        s_unary_bf16 = F.linear(h_flat, self.df_lm_head)
        top16_vals_bf16, s_top16_ids = torch.topk(s_unary_bf16, k=16, dim=-1, largest=True, sorted=True)
        return h_flat, top16_vals_bf16.to(torch.float32), s_top16_ids

    @torch.no_grad()
    def export_patched_nvfp4(self, out_dir: pathlib.Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        sd = load_safetensors_raw(self.nvfp4_dir / "model.safetensors", device="cpu")
        tensors: Dict[str, Tuple[str, torch.Tensor]] = {}
        for name, t in sd.items():
            tensors[name] = (ST_FROM_TORCH[t.dtype], t)
        tensors["candidate_selector.hidden_projection.weight"] = (
            "BF16",
            self.selector_proj.detach().to(torch.bfloat16).cpu(),
        )
        tensors["candidate_selector.predecessor_codebook"] = (
            "BF16",
            self.pred_cb.detach().to(torch.bfloat16).cpu(),
        )
        tensors["candidate_selector.successor_codebook"] = (
            "BF16",
            self.succ_cb.detach().to(torch.bfloat16).cpu(),
        )
        assert len(tensors) == 153
        save_safetensors_raw(out_dir / "model.safetensors", tensors)
        for fn in ["config.json", "hf_quant_config.json", "model.safetensors.index.json", "LICENSE", "NOTICE"]:
            src = self.nvfp4_dir / fn
            if src.exists():
                shutil.copy2(src, out_dir / fn)


class EmaShadow:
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


def ste_bf16(w_f32: torch.Tensor) -> torch.Tensor:
    wb = w_f32.to(torch.bfloat16).to(torch.float32)
    return w_f32 + (wb - w_f32).detach()


def compute_selector_step(
    model: FrozenStage2BackboneAndSelector,
    rec: Dict[str, Any],
    shard: LoadedShard,
    frontiers_list: List[int],
    slot_weights: torch.Tensor,
    l2_sp_weight: float = 0.015,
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

        h_flat, unary_16, s_top16_ids = model.forward_frozen_backbone(taps_seq, frontiers, anchors)

        match_mat = s_top16_ids.unsqueeze(-1) == top64_ids.unsqueeze(1)
        p_on_s16 = (match_mat.to(torch.float32) * p64.unsqueeze(1)).sum(dim=-1)
        t_mass_16 = p_on_s16.sum(dim=-1, keepdim=True).clamp(min=1e-7)
        p_cond_16 = p_on_s16 / t_mass_16
        p_cond_log = torch.log(p_cond_16.clamp(min=1e-12))

        prev_ids = ids_gpu[pos_grid].reshape(M * 15)
        pred_vec0 = model.pred_cb0[prev_ids].to(torch.float32)
        succ_mat0 = model.succ_cb0[s_top16_ids].to(torch.float32)
        g_proj0 = F.linear(h_flat.to(torch.float32), model.selector_proj0.to(torch.float32))

    sp_q = ste_bf16(model.selector_proj)
    pred_vec = ste_bf16(F.embedding(prev_ids, model.pred_cb))
    succ_mat = ste_bf16(F.embedding(s_top16_ids, model.succ_cb))
    g_proj = F.linear(h_flat.to(torch.float32), sp_q)

    edge_dots = (succ_mat * (pred_vec * g_proj).unsqueeze(1)).sum(dim=-1)
    sel_scores = unary_16 + edge_dots
    sel_logp = F.log_softmax(sel_scores, dim=-1)
    q_sel = sel_logp.exp()

    alpha_per_row = torch.minimum(p_on_s16, q_sel).sum(dim=-1).view(M, 15)
    tv_loss_per_row = 1.0 - alpha_per_row
    sel_kl_per_row = (p_cond_16 * (p_cond_log - sel_logp)).sum(dim=-1).view(M, 15)

    active_l2_sp = (
        (pred_vec - pred_vec0).pow(2).mean()
        + (succ_mat - succ_mat0).pow(2).mean()
        + 0.25 * (g_proj - g_proj0).pow(2).mean()
    )

    loss_slots = 1.5 * tv_loss_per_row.mean(dim=0) + 1.0 * sel_kl_per_row.mean(dim=0)
    total_loss = (loss_slots * slot_weights).sum() + l2_sp_weight * active_l2_sp

    with torch.no_grad():
        cum_alpha = torch.cumprod(alpha_per_row, dim=-1)
        exp_tok = float((1.0 + cum_alpha.sum(dim=-1)).mean().item())
        sel_top3_idx = torch.topk(sel_scores, k=3, dim=-1).indices
        sel_top3_toks = torch.gather(s_top16_ids, dim=-1, index=sel_top3_idx).view(M, 15, 3)
        s0_top1 = float((sel_top3_toks[:, 0, 0] == t_top1[:, 0]).float().mean().item())
        s0_top3 = float((sel_top3_toks[:, 0, :] == t_top1[:, 0].unsqueeze(-1)).any(dim=-1).float().mean().item())
        all_top1 = float((sel_top3_toks[:, :, 0] == t_top1).float().mean().item())
        all_top3 = float((sel_top3_toks == t_top1.unsqueeze(-1)).any(dim=-1).float().mean().item())
        recall16 = float(p_on_s16.sum(dim=-1).mean().item())

    return total_loss, {
        "exp_tok": exp_tok,
        "alpha0": float(alpha_per_row[:, 0].mean().item()),
        "s0_top1": s0_top1,
        "s0_top3": s0_top3,
        "all_top1": all_top1,
        "all_top3": all_top3,
        "recall16": recall16,
        "sel_kl": float(sel_kl_per_row.mean().item()),
    }


@torch.no_grad()
def evaluate_val(
    model: FrozenStage2BackboneAndSelector, val_shard: LoadedShard, slot_weights: torch.Tensor
) -> Dict[str, float]:
    agg: Dict[str, float] = {}
    n_blocks = 0
    for rec in val_shard.records:
        P = rec["prompt_len"]
        L = rec["length"]
        lo = max(1, P - 1)
        hi = L - 16
        if hi <= lo:
            continue
        M = min(24, hi - lo + 1)
        fs = [lo] if M == 1 else [lo + round(j * (hi - lo) / (M - 1)) for j in range(M)]
        _, m = compute_selector_step(model, rec, val_shard, fs, slot_weights)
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

    epochs = int(os.environ.get("STAGE2B_EPOCHS", "2"))
    val_every = int(os.environ.get("STAGE2B_VAL_EVERY", "60"))

    val_shard = LoadedShard(
        STAGE1_DATA_DIR / "val_index.jsonl",
        STAGE1_DATA_DIR / "val_taps.bf16",
        STAGE1_DATA_DIR / "val_norm.bf16",
    )
    shard_list = discover_train_shards()
    assert shard_list, "No training shards found!"

    total_train_seqs = 0
    for _, idx_p, _, _ in shard_list:
        recs = [json.loads(ln) for ln in idx_p.read_text().splitlines() if ln.strip()]
        total_train_seqs += sum(1 for r in recs if (r["length"] - 16) > max(1, r["prompt_len"] - 1))

    model = FrozenStage2BackboneAndSelector(STAGE2_NVFP4_DIR, TARGET_DIR, device="cuda")
    trainable = [model.selector_proj, model.pred_cb, model.succ_cb]
    ema = EmaShadow(trainable, decay=0.985)

    raw_sw = torch.tensor([0.88 ** s for s in range(15)], device="cuda", dtype=torch.float32)
    slot_weights = raw_sw / raw_sw.sum()

    t0 = time.time()
    val0 = evaluate_val(model, val_shard, slot_weights)
    print(
        f"[Stage2b Step 0000 | Frozen Stage-2 Baseline (M=24 dense val)] "
        f"exp_tok={val0['exp_tok']:.4f} alpha0={val0['alpha0']:.4f} "
        f"s0_top1={val0['s0_top1']*100:.2f}% s0_top3={val0['s0_top3']*100:.2f}% "
        f"all_top1={val0['all_top1']*100:.2f}% all_top3={val0['all_top3']*100:.2f}% "
        f"recall16={val0['recall16']*100:.2f}% sel_kl={val0['sel_kl']:.4f} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    best_exp_tok = val0["exp_tok"]
    best_sel_kl = val0["sel_kl"]
    exported_any = False
    history: List[Dict[str, Any]] = [{"step": 0, "val": val0}]

    grad_accum = 2
    total_opt_steps = max(1, (epochs * total_train_seqs) // grad_accum)
    warmup_steps = max(10, total_opt_steps // 10)
    lr_proj = 2.5e-5
    lr_cb = 2.5e-4

    optimizer = torch.optim.AdamW(
        [
            {"params": [model.selector_proj], "lr": lr_proj, "base_lr": lr_proj},
            {"params": [model.pred_cb, model.succ_cb], "lr": lr_cb, "base_lr": lr_cb},
        ],
        betas=(0.9, 0.98),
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

    def run_ema_val(step_num: int, is_final: bool = False) -> None:
        nonlocal best_exp_tok, best_sel_kl, exported_any
        tv = time.time()
        bak = ema.swap_in()
        try:
            vm = evaluate_val(model, val_shard, slot_weights)
            history.append({"step": step_num, "val": vm})
            improved = (vm["exp_tok"] > best_exp_tok) and (vm["sel_kl"] < val0["sel_kl"])
            tag = " **NEW BEST -> EXPORTING CANDIDATE**" if improved else ""
            lbl = "FINAL EMA VAL" if is_final else "EMA VAL"
            print(
                f"  >>> [{lbl} step {step_num:04d}] exp_tok={vm['exp_tok']:.4f} ({vm['exp_tok']-val0['exp_tok']:+.4f}) "
                f"sel_kl={vm['sel_kl']:.4f} ({vm['sel_kl']-val0['sel_kl']:+.4f}) "
                f"alpha0={vm['alpha0']:.4f} s0_top1={vm['s0_top1']*100:.2f}% s0_top3={vm['s0_top3']*100:.2f}% "
                f"all_top1={vm['all_top1']*100:.2f}% all_top3={vm['all_top3']*100:.2f}% "
                f"({time.time()-tv:.1f}s){tag}",
                flush=True,
            )
            if improved:
                best_exp_tok = vm["exp_tok"]
                best_sel_kl = vm["sel_kl"]
                exported_any = True
                model.export_patched_nvfp4(CANDIDATE_OUT_DIR)
        finally:
            ema.restore(bak)
        METRICS_JSON.write_text(
            json.dumps(
                {
                    "val0": val0,
                    "best_exp_tok": best_exp_tok,
                    "best_sel_kl": best_sel_kl,
                    "exported_any": exported_any,
                    "history": history,
                },
                indent=2,
            )
        )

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
                M = min(20, hi - lo + 1)
                fs = rng.sample(range(lo, hi + 1), M) if (hi - lo + 1) >= M else [lo]

                loss, m = compute_selector_step(model, rec, shard, fs, slot_weights)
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
                        mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                    for pg in optimizer.param_groups:
                        pg["lr"] = pg["base_lr"] * mult

                    gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0).item())
                    optimizer.step()
                    ema.update()
                    optimizer.zero_grad(set_to_none=True)

                    if opt_step % 25 == 0:
                        el = time.time() - t_train
                        avg = {k: v / max(1, run_n) for k, v in run_m.items()}
                        print(
                            f"[ep {ep+1}/{epochs} step {opt_step:04d}/{total_opt_steps:04d} | {sid}] "
                            f"mult={mult:.2f} gnorm={gnorm:.2f} exp_tok={avg['exp_tok']:.4f} "
                            f"sel_kl={avg['sel_kl']:.4f} all_top1={avg['all_top1']*100:.1f}% ({el:.0f}s)",
                            flush=True,
                        )
                        run_m.clear()
                        run_n = 0

                    if opt_step % val_every == 0:
                        run_ema_val(opt_step, is_final=False)

            del shard
            gc.collect()

    run_ema_val(opt_step, is_final=True)
    print(
        f"STAGE 2B COMPLETE in {time.time() - t_train:.1f}s! "
        f"Val exp_tok: {val0['exp_tok']:.4f} -> {best_exp_tok:.4f} ({best_exp_tok - val0['exp_tok']:+.4f}), "
        f"sel_kl: {val0['sel_kl']:.4f} -> {best_sel_kl:.4f} (exported={exported_any})",
        flush=True,
    )


if __name__ == "__main__":
    main()
