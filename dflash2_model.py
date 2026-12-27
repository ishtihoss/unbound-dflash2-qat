#!/usr/bin/env python3
"""Exact PyTorch QAT model, safetensors serializer, and NVFP4 exporter for Meta DFlash-2
(Muse-Glimmer-1.5-30B-Unbound-FP8 speculative drafter on NVIDIA GB10 sm_121a).

Matches mengine's CUDA kernels (src/kernels/dflash/dflash.cu, src/model/forward.cpp,
src/kernels/fp8/bf16_head_embed.cu, src/kernels/common/nvfp4_codec.cuh) down to exact
RoPE frequencies, grouped 2-tap conv boundary conditions, shared QKV & Gate/Up scale2,
and round-to-nearest-even E2M1 + E4M3 group-16 NVFP4 quantization.
"""
from __future__ import annotations

import json
import math
import pathlib
import shutil
import struct
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DTYPE_FROM_ST = {
    "BF16": (torch.bfloat16, 2),
    "F32": (torch.float32, 4),
    "F16": (torch.float16, 2),
    "U8": (torch.uint8, 1),
    "F8_E4M3": (torch.float8_e4m3fn, 1),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
}

E2M1_VALS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def load_safetensors_raw(path: str | pathlib.Path, device: str = "cpu") -> Dict[str, torch.Tensor]:
    path = pathlib.Path(path)
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        data_offset = 8 + hdr_len
        raw = memoryview(f.read())
    out: Dict[str, torch.Tensor] = {}
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        dt, _ = DTYPE_FROM_ST[info["dtype"]]
        beg, end = info["data_offsets"]
        buf = bytearray(raw[beg:end])
        t = torch.frombuffer(buf, dtype=torch.uint8).view(dt).reshape(info["shape"])
        out[name] = t.to(device)
    return out


def load_sharded_tensor(model_dir: str | pathlib.Path, tensor_name: str, device: str = "cpu") -> torch.Tensor:
    model_dir = pathlib.Path(model_dir)
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.exists():
        idx = json.loads(idx_path.read_text())
        shard = model_dir / idx["weight_map"][tensor_name]
    else:
        shard = model_dir / "model.safetensors"
    with open(shard, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        info = hdr[tensor_name]
        beg, end = info["data_offsets"]
        f.seek(8 + hdr_len + beg)
        buf = bytearray(f.read(end - beg))
    dt, _ = DTYPE_FROM_ST[info["dtype"]]
    return torch.frombuffer(buf, dtype=torch.uint8).view(dt).reshape(info["shape"]).to(device)


def save_safetensors_raw(path: str | pathlib.Path, tensors: Dict[str, Tuple[str, torch.Tensor]]) -> None:
    """tensors: name -> (st_dtype_str, cpu_contiguous_tensor)."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = {}
    offset = 0
    chunks = []
    for name in sorted(tensors.keys()):
        st_dt, t = tensors[name]
        t_cpu = t.detach().contiguous().cpu()
        b = bytes(t_cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
        hdr[name] = {
            "dtype": st_dt,
            "shape": list(t_cpu.shape),
            "data_offsets": [offset, offset + len(b)],
        }
        offset += len(b)
        chunks.append(b)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in chunks:
            f.write(b)


def compute_nvfp4_scale2(*weights: torch.Tensor) -> float:
    amax = 0.0
    for w in weights:
        m = float(w.detach().abs().max().item())
        if m > amax:
            amax = m
    return (amax / (6.0 * 448.0)) if amax > 0.0 else 1.0


@torch.no_grad()
def nvfp4_quantize_matrix(w: torch.Tensor, scale2: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Matches mengine bf16_to_nvfp4_rows_kernel (bf16_head_embed.cu:350-381) bit-for-bit."""
    N, K = w.shape
    assert K % 16 == 0
    v = w.to(torch.float32).reshape(N, K // 16, 16)
    bmax = v.abs().amax(dim=-1)  # [N, K//16]
    if scale2 > 0.0:
        raw_sc = torch.where(bmax > 0.0, torch.clamp(bmax / (6.0 * scale2), min=2.0**-9, max=448.0), torch.zeros_like(bmax))
    else:
        raw_sc = torch.zeros_like(bmax)
    s_fp8 = raw_sc.to(torch.float8_e4m3fn)
    eff = s_fp8.to(torch.float32).unsqueeze(-1) * scale2  # [N, K//16, 1]
    u = torch.where(eff > 0.0, v / eff, torch.zeros_like(v))

    sign = torch.signbit(u).to(torch.uint8) << 3
    a = u.abs()
    mag = (
        (a > 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a > 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a > 2.5).to(torch.uint8)
        + (a >= 3.5).to(torch.uint8)
        + (a > 5.0).to(torch.uint8)
    )
    nib = sign | mag
    packed = (nib[..., 0::2] | (nib[..., 1::2] << 4)).reshape(N, K // 2).contiguous()  # [N, K//2] uint8

    lut = torch.tensor(E2M1_VALS, device=w.device, dtype=torch.float32)
    deq = lut[mag.long()] * torch.where(torch.signbit(u), -1.0, 1.0) * eff
    return packed, s_fp8.contiguous(), deq.reshape(N, K).to(torch.bfloat16)


def nvfp4_fake_quant_ste(w: torch.Tensor, scale2: float) -> torch.Tensor:
    with torch.no_grad():
        _, _, deq = nvfp4_quantize_matrix(w, scale2)
    return w + (deq.to(w.dtype) - w).detach()


def fp8_block128_fake_quant_ste(w: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        N, K = w.shape
        assert N % 128 == 0 and K % 128 == 0
        wb = w.to(torch.float32).reshape(N // 128, 128, K // 128, 128)
        amax = wb.abs().amax(dim=(1, 3), keepdim=True)
        sc = torch.where(amax > 0.0, amax / 448.0, torch.ones_like(amax))
        q = torch.clamp(wb / sc, -448.0, 448.0).to(torch.float8_e4m3fn)
        deq = (q.to(torch.float32) * sc).reshape(N, K).to(w.dtype)
    return w + (deq - w).detach()


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.to(torch.float32)
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * w.to(torch.float32)).to(torch.bfloat16)


class RoPE500k(nn.Module):
    def __init__(self, head_dim: int = 128, theta: float = 500000.0) -> None:
        super().__init__()
        inv_freq = torch.exp(
            (-math.log(theta) / (head_dim // 2))
            * torch.arange(0, head_dim // 2, dtype=torch.float64)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """x: [..., H, 128] bfloat16, positions: [...] int64 -> [..., H, 128] bfloat16."""
        angles = positions.to(torch.float64).unsqueeze(-1) * self.inv_freq  # [..., 64]
        sin = torch.sin(angles).to(torch.float32).unsqueeze(-2)  # [..., 1, 64]
        cos = torch.cos(angles).to(torch.float32).unsqueeze(-2)  # [..., 1, 64]
        xf = x.to(torch.float32)
        x0 = xf[..., :64]
        x1 = xf[..., 64:]
        y0 = x0 * cos - x1 * sin
        y1 = x1 * cos + x0 * sin
        return torch.cat([y0, y1], dim=-1).to(torch.bfloat16)


class DFlashGroupedConvTrain(nn.Module):
    def __init__(self, hidden_size: int = 6656, group_size: int = 16) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.group_size = group_size
        self.num_groups = hidden_size // group_size  # 416
        self.base_kernel = nn.Parameter(torch.empty(2, 2, hidden_size, dtype=torch.bfloat16))
        self.kernel_projection = nn.Parameter(torch.empty(4 * self.num_groups, hidden_size, dtype=torch.bfloat16))

    def _conv(self, x: torch.Tensor, delta_side: torch.Tensor, base_side: torch.Tensor) -> torch.Tensor:
        """x: [M, 16, 6656], delta_side: [M, 16, 2, 416], base_side: [2, 6656]."""
        M, B, H = x.shape
        xg = x.to(torch.float32).view(M, B, self.num_groups, self.group_size)
        bg = base_side.to(torch.float32).view(1, 1, 2, self.num_groups, self.group_size)
        dg = delta_side.to(torch.float32).unsqueeze(-1)  # [M, B, 2, 416, 1]
        c0 = bg[:, :, 0] + dg[:, :, 0]  # [M, B, 416, 16]
        c1 = bg[:, :, 1] + dg[:, :, 1]  # [M, B, 416, 16]
        out = c0 * xg
        shifted = torch.zeros_like(xg)
        shifted[:, 1:] = xg[:, :-1]
        out = out + c1 * shifted
        return out.reshape(M, B, H).to(torch.bfloat16)

    def prepare(self, norm_x: torch.Tensor, qat: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        kp = fp8_block128_fake_quant_ste(self.kernel_projection) if qat else self.kernel_projection
        proj = F.linear(norm_x, kp.to(norm_x.dtype))  # [M, 16, 1664]
        M, B, _ = proj.shape
        proj4 = proj.view(M, B, 2, 2, self.num_groups)
        y = self._conv(norm_x, proj4[:, :, 0], self.base_kernel[0])
        return y, proj4[:, :, 1]

    def finish(self, sub_out: torch.Tensor, coeff1: torch.Tensor) -> torch.Tensor:
        return self._conv(sub_out, coeff1, self.base_kernel[1])


class DFlashLayerTrain(nn.Module):
    def __init__(self, hidden_size: int = 6656, inter_size: int = 19968) -> None:
        super().__init__()
        self.input_layernorm = nn.Parameter(torch.empty(hidden_size, dtype=torch.bfloat16))
        self.post_attention_layernorm = nn.Parameter(torch.empty(hidden_size, dtype=torch.bfloat16))
        self.q_norm = nn.Parameter(torch.empty(128, dtype=torch.bfloat16))
        self.k_norm = nn.Parameter(torch.empty(128, dtype=torch.bfloat16))
        self.q_proj = nn.Parameter(torch.empty(4096, hidden_size, dtype=torch.bfloat16))
        self.k_proj = nn.Parameter(torch.empty(1024, hidden_size, dtype=torch.bfloat16))
        self.v_proj = nn.Parameter(torch.empty(1024, hidden_size, dtype=torch.bfloat16))
        self.o_proj = nn.Parameter(torch.empty(hidden_size, 4096, dtype=torch.bfloat16))
        self.gate_proj = nn.Parameter(torch.empty(inter_size, hidden_size, dtype=torch.bfloat16))
        self.up_proj = nn.Parameter(torch.empty(inter_size, hidden_size, dtype=torch.bfloat16))
        self.down_proj = nn.Parameter(torch.empty(hidden_size, inter_size, dtype=torch.bfloat16))
        self.attention_conv = DFlashGroupedConvTrain(hidden_size, 16)
        self.mlp_conv = DFlashGroupedConvTrain(hidden_size, 16)

    def get_qkv_weights(self, qat: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not qat:
            return self.q_proj, self.k_proj, self.v_proj
        s2 = compute_nvfp4_scale2(self.q_proj, self.k_proj, self.v_proj)
        return (
            nvfp4_fake_quant_ste(self.q_proj, s2),
            nvfp4_fake_quant_ste(self.k_proj, s2),
            nvfp4_fake_quant_ste(self.v_proj, s2),
        )

    def get_mlp_weights(self, qat: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not qat:
            return self.o_proj, self.gate_proj, self.up_proj, self.down_proj
        s2_o = compute_nvfp4_scale2(self.o_proj)
        s2_gu = compute_nvfp4_scale2(self.gate_proj, self.up_proj)
        s2_d = compute_nvfp4_scale2(self.down_proj)
        return (
            nvfp4_fake_quant_ste(self.o_proj, s2_o),
            nvfp4_fake_quant_ste(self.gate_proj, s2_gu),
            nvfp4_fake_quant_ste(self.up_proj, s2_gu),
            nvfp4_fake_quant_ste(self.down_proj, s2_d),
        )


class DFlash2TrainModel(nn.Module):
    def __init__(self, bf16_assistant_dir: str | pathlib.Path, target_model_dir: str | pathlib.Path, device: str = "cuda") -> None:
        super().__init__()
        self.fc = nn.Parameter(torch.empty(6656, 33280, dtype=torch.bfloat16))
        self.hidden_norm = nn.Parameter(torch.empty(6656, dtype=torch.bfloat16))
        self.norm = nn.Parameter(torch.empty(6656, dtype=torch.bfloat16))
        self.layers = nn.ModuleList([DFlashLayerTrain() for _ in range(5)])
        self.selector_proj = nn.Parameter(torch.empty(256, 6656, dtype=torch.bfloat16))
        self.pred_cb = nn.Parameter(torch.empty(202048, 256, dtype=torch.bfloat16))
        self.succ_cb = nn.Parameter(torch.empty(202048, 256, dtype=torch.bfloat16))
        self.rope = RoPE500k(128, 500000.0)

        sd = load_safetensors_raw(pathlib.Path(bf16_assistant_dir) / "model.safetensors", device="cpu")
        with torch.no_grad():
            self.fc.copy_(sd["fc.weight"])
            self.hidden_norm.copy_(sd["hidden_norm.weight"])
            self.norm.copy_(sd["norm.weight"])
            self.selector_proj.copy_(sd["candidate_selector.hidden_projection.weight"])
            self.pred_cb.copy_(sd["candidate_selector.predecessor_codebook"])
            self.succ_cb.copy_(sd["candidate_selector.successor_codebook"])
            for l in range(5):
                lp = f"layers.{l}"
                ly = self.layers[l]
                ly.input_layernorm.copy_(sd[f"{lp}.input_layernorm.weight"])
                ly.post_attention_layernorm.copy_(sd[f"{lp}.post_attention_layernorm.weight"])
                ly.q_norm.copy_(sd[f"{lp}.self_attn.q_norm.weight"])
                ly.k_norm.copy_(sd[f"{lp}.self_attn.k_norm.weight"])
                ly.q_proj.copy_(sd[f"{lp}.self_attn.q_proj.weight"])
                ly.k_proj.copy_(sd[f"{lp}.self_attn.k_proj.weight"])
                ly.v_proj.copy_(sd[f"{lp}.self_attn.v_proj.weight"])
                ly.o_proj.copy_(sd[f"{lp}.self_attn.o_proj.weight"])
                ly.gate_proj.copy_(sd[f"{lp}.mlp.gate_proj.weight"])
                ly.up_proj.copy_(sd[f"{lp}.mlp.up_proj.weight"])
                ly.down_proj.copy_(sd[f"{lp}.mlp.down_proj.weight"])
                ly.attention_conv.base_kernel.copy_(sd[f"{lp}.attention_conv.base_kernel"])
                ly.attention_conv.kernel_projection.copy_(sd[f"{lp}.attention_conv.kernel_projection.weight"])
                ly.mlp_conv.base_kernel.copy_(sd[f"{lp}.mlp_conv.base_kernel"])
                ly.mlp_conv.kernel_projection.copy_(sd[f"{lp}.mlp_conv.kernel_projection.weight"])
        del sd

        # Load frozen Unbound embed_tokens and lm_head, plus exact startup-NVFP4-quantized df_lm_head!
        embed = load_sharded_tensor(target_model_dir, "model.language_model.embed_tokens.weight", device=device)
        lm_head = load_sharded_tensor(target_model_dir, "lm_head.weight", device=device)
        self.register_buffer("embed_tokens", embed, persistent=False)
        self.register_buffer("target_lm_head", lm_head, persistent=False)

        self.to(device)
        s2_lm = compute_nvfp4_scale2(self.target_lm_head)
        _, _, df_lm_deq = nvfp4_quantize_matrix(self.target_lm_head, s2_lm)
        self.register_buffer("df_lm_head", df_lm_deq, persistent=False)

    def forward_blocks(
        self,
        taps_seq: torch.Tensor,      # [L, 33280] bfloat16
        frontiers: torch.Tensor,     # [M] int64 frontier positions F_m (context covers 0..F_m-1)
        anchor_ids: torch.Tensor,    # [M] int64 token ID at F_m
        qat: bool = True,
    ) -> torch.Tensor:
        """Returns draft final RMSNormed hidden states [M, 15, 6656] bfloat16 for slots s=0..14."""
        device = taps_seq.device
        L = taps_seq.shape[0]
        M = frontiers.shape[0]
        B = 16

        fc_w = nvfp4_fake_quant_ste(self.fc, compute_nvfp4_scale2(self.fc)) if qat else self.fc
        ctx_h = rmsnorm(F.linear(taps_seq, fc_w), self.hidden_norm, 1e-5)  # [L, 6656]
        ctx_pos = torch.arange(L, device=device, dtype=torch.long)

        # Block input embeddings: row 0 = anchor, rows 1..15 = mask 201818 (WITHOUT embed_norm!)
        mask_emb = self.embed_tokens[201818].view(1, 1, 6656).expand(M, 15, 6656)
        anc_emb = self.embed_tokens[anchor_ids].unsqueeze(1)  # [M, 1, 6656]
        x = torch.cat([anc_emb, mask_emb], dim=1).contiguous()  # [M, 16, 6656]
        blk_pos = frontiers.unsqueeze(1) + torch.arange(B, device=device, dtype=torch.long).unsqueeze(0)  # [M, 16]

        # Attention mask for context [L] + block [16]: context pos p in [max(0, F_m - 2047), F_m), all 16 block tokens valid!
        p_idx = ctx_pos.unsqueeze(0)  # [1, L]
        f_col = frontiers.unsqueeze(1)  # [M, 1]
        ctx_valid = (p_idx >= torch.clamp(f_col - 2047, min=0)) & (p_idx < f_col)  # [M, L]
        blk_valid = torch.ones((M, B), dtype=torch.bool, device=device)
        full_valid = torch.cat([ctx_valid, blk_valid], dim=1)  # [M, L + 16]
        # SDPA boolean mask: [M, 1, 16, L + 16]
        attn_mask = full_valid[:, None, None, :].expand(M, 1, B, L + B)

        norm_x = rmsnorm(x, self.layers[0].input_layernorm, 1e-5)
        for l_idx, ly in enumerate(self.layers):
            wq, wk, wv = ly.get_qkv_weights(qat)
            wo, wg, wu, wd = ly.get_mlp_weights(qat)

            # Context KV [L, 8, 128]
            k_ctx = rmsnorm(F.linear(ctx_h, wk).view(L, 8, 128), ly.k_norm, 1e-5)
            k_ctx = self.rope(k_ctx, ctx_pos)  # [L, 8, 128]
            v_ctx = F.linear(ctx_h, wv).view(L, 8, 128)

            # Block attention conv prepare + QKV
            conv_in_a, coeff_a = ly.attention_conv.prepare(norm_x, qat=qat)
            q_blk = rmsnorm(F.linear(conv_in_a, wq).view(M, B, 32, 128), ly.q_norm, 1e-5)
            q_blk = self.rope(q_blk, blk_pos)  # [M, 16, 32, 128]
            k_blk = rmsnorm(F.linear(conv_in_a, wk).view(M, B, 8, 128), ly.k_norm, 1e-5)
            k_blk = self.rope(k_blk, blk_pos)  # [M, 16, 8, 128]
            v_blk = F.linear(conv_in_a, wv).view(M, B, 8, 128)

            # Concatenate context KV [M, L, 8, 128] + block KV [M, 16, 8, 128]
            k_all = torch.cat([k_ctx.unsqueeze(0).expand(M, -1, -1, -1), k_blk], dim=1)  # [M, L+16, 8, 128]
            v_all = torch.cat([v_ctx.unsqueeze(0).expand(M, -1, -1, -1), v_blk], dim=1)

            # GQA-4 SDPA: transpose to [M, H, S, D]
            q_t = q_blk.permute(0, 2, 1, 3)  # [M, 32, 16, 128]
            k_t = k_all.permute(0, 2, 1, 3).repeat_interleave(4, dim=1)  # [M, 32, L+16, 128]
            v_t = v_all.permute(0, 2, 1, 3).repeat_interleave(4, dim=1)
            attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask, is_causal=False)
            attn_out = attn_out.permute(0, 2, 1, 3).reshape(M, B, 4096)

            sub_a = F.linear(attn_out, wo)
            fin_a = ly.attention_conv.finish(sub_a, coeff_a)
            x = (x.to(torch.float32) + fin_a.to(torch.float32)).to(torch.bfloat16)
            norm_x = rmsnorm(x, ly.post_attention_layernorm, 1e-5)

            # MLP with grouped 2-tap conv
            conv_in_m, coeff_m = ly.mlp_conv.prepare(norm_x, qat=qat)
            gate = F.silu(F.linear(conv_in_m, wg).to(torch.float32))
            up = F.linear(conv_in_m, wu).to(torch.float32)
            mlp_mid = (gate * up).to(torch.bfloat16)
            sub_m = F.linear(mlp_mid, wd)
            fin_m = ly.mlp_conv.finish(sub_m, coeff_m)
            x = (x.to(torch.float32) + fin_m.to(torch.float32)).to(torch.bfloat16)

            if l_idx + 1 < len(self.layers):
                norm_x = rmsnorm(x, self.layers[l_idx + 1].input_layernorm, 1e-5)
            else:
                # norm_start_row = 1: rows 1..15 predict draft slots 0..14!
                norm_x = rmsnorm(x[:, 1:, :], self.norm, 1e-5)
        return norm_x  # [M, 15, 6656]

    @torch.no_grad()
    def greedy_draft_15(self, norm_15: torch.Tensor, anchor_id: int) -> Tuple[list[int], torch.Tensor, torch.Tensor]:
        """Exact replica of mengine dflash_topk16 + dflash_select_candidates (greedy)."""
        h = norm_15[0]  # [15, 6656]
        unary = F.linear(h.to(torch.float32), self.df_lm_head.to(torch.float32))  # [15, 202048]
        top_vals, top_ids = torch.topk(unary, k=16, dim=-1, largest=True, sorted=True)
        g_proj = F.linear(h.to(torch.float32), self.selector_proj.to(torch.float32))  # [15, 256]
        prev = anchor_id
        drafts = []
        for s in range(15):
            cids = top_ids[s]  # [16]
            succ = self.succ_cb[cids].to(torch.float32)  # [16, 256]
            pred = self.pred_cb[prev].to(torch.float32)  # [256]
            dots = (succ * (pred * g_proj[s]).unsqueeze(0)).sum(dim=-1)  # [16]
            scores = top_vals[s] + dots
            best_c = int(torch.argmax(scores).item())
            prev = int(cids[best_c].item())
            drafts.append(prev)
        return drafts, top_vals, top_ids

    @torch.no_grad()
    def export_nvfp4(self, out_dir: str | pathlib.Path, template_nvfp4_dir: str | pathlib.Path) -> None:
        out_dir = pathlib.Path(out_dir)
        template_nvfp4_dir = pathlib.Path(template_nvfp4_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        tensors: Dict[str, Tuple[str, torch.Tensor]] = {}

        def add_bf16(name: str, p: torch.Tensor) -> None:
            tensors[name] = ("BF16", p.detach().to(torch.bfloat16).cpu())

        def add_nvfp4(prefix: str, p: torch.Tensor, scale2: float) -> None:
            packed, s_fp8, _ = nvfp4_quantize_matrix(p.detach(), scale2)
            tensors[f"{prefix}.weight"] = ("U8", packed.cpu())
            tensors[f"{prefix}.weight_scale"] = ("F8_E4M3", s_fp8.cpu())
            tensors[f"{prefix}.weight_scale_2"] = ("F32", torch.tensor(scale2, dtype=torch.float32))

        add_nvfp4("fc", self.fc, compute_nvfp4_scale2(self.fc))
        add_bf16("hidden_norm.weight", self.hidden_norm)
        add_bf16("norm.weight", self.norm)
        add_bf16("candidate_selector.hidden_projection.weight", self.selector_proj)
        add_bf16("candidate_selector.predecessor_codebook", self.pred_cb)
        add_bf16("candidate_selector.successor_codebook", self.succ_cb)

        for l_idx, ly in enumerate(self.layers):
            lp = f"layers.{l_idx}"
            add_bf16(f"{lp}.input_layernorm.weight", ly.input_layernorm)
            add_bf16(f"{lp}.post_attention_layernorm.weight", ly.post_attention_layernorm)
            add_bf16(f"{lp}.self_attn.q_norm.weight", ly.q_norm)
            add_bf16(f"{lp}.self_attn.k_norm.weight", ly.k_norm)
            add_bf16(f"{lp}.attention_conv.base_kernel", ly.attention_conv.base_kernel)
            add_bf16(f"{lp}.attention_conv.kernel_projection.weight", ly.attention_conv.kernel_projection)
            add_bf16(f"{lp}.mlp_conv.base_kernel", ly.mlp_conv.base_kernel)
            add_bf16(f"{lp}.mlp_conv.kernel_projection.weight", ly.mlp_conv.kernel_projection)

            s2_qkv = compute_nvfp4_scale2(ly.q_proj, ly.k_proj, ly.v_proj)
            add_nvfp4(f"{lp}.self_attn.q_proj", ly.q_proj, s2_qkv)
            add_nvfp4(f"{lp}.self_attn.k_proj", ly.k_proj, s2_qkv)
            add_nvfp4(f"{lp}.self_attn.v_proj", ly.v_proj, s2_qkv)
            add_nvfp4(f"{lp}.self_attn.o_proj", ly.o_proj, compute_nvfp4_scale2(ly.o_proj))

            s2_gu = compute_nvfp4_scale2(ly.gate_proj, ly.up_proj)
            add_nvfp4(f"{lp}.mlp.gate_proj", ly.gate_proj, s2_gu)
            add_nvfp4(f"{lp}.mlp.up_proj", ly.up_proj, s2_gu)
            add_nvfp4(f"{lp}.mlp.down_proj", ly.down_proj, compute_nvfp4_scale2(ly.down_proj))

        assert len(tensors) == 153, f"Expected 153 NVFP4 tensors, got {len(tensors)}"
        save_safetensors_raw(out_dir / "model.safetensors", tensors)
        for fn in ["config.json", "hf_quant_config.json", "model.safetensors.index.json"]:
            src = template_nvfp4_dir / fn
            if src.exists():
                shutil.copy2(src, out_dir / fn)
