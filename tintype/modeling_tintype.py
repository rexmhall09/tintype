"""Tintype PyTorch & Hugging Face (trust_remote_code=True) model implementation.

Native Bidirectional Masked Diffusion Transformer (149M parameters) with alternating
global/local RoPE attention, bias-free LayerNorm, GeGLU MLPs, and anchor-guided
parallel diffusion decoding with low-confidence polish waves.
Compatible with Transformers 4.x and 5.x, CPU, Apple Silicon MPS, CUDA, and ONNX export.
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import MaskedLMOutput

from .configuration_tintype import TintypeConfig


class LayerNormNoBias(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x.float(), (self.dim,), weight=self.weight.float(), bias=None, eps=self.eps).to(x.dtype)


def _build_rope_cache(max_seq_len: int, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) * (2.0 / head_dim)))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


class BidirectionalAttention(nn.Module):
    def __init__(self, cfg: TintypeConfig, is_global: bool) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim ** -0.5
        self.is_global = is_global
        self.Wqkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.Wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        local_bias: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.Wqkv(x).view(B, L, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if not self.is_global and local_bias is not None:
            scores = scores + local_bias.to(scores.dtype)
        if attention_mask is not None:
            mask = (1.0 - attention_mask[:, None, None, :].to(scores.dtype)) * -1e9
            scores = scores + mask
        probs = F.softmax(scores.float(), dim=-1).to(v.dtype)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, L, D)
        return self.Wo(out)


class GeGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.Wi = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.Wo = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp, gate = self.Wi(x).chunk(2, dim=-1)
        return self.Wo(F.gelu(inp) * gate)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: TintypeConfig, layer_idx: int) -> None:
        super().__init__()
        self.is_global = (layer_idx % cfg.global_attn_every_n_layers) == 0
        self.attn_norm = None if layer_idx == 0 else LayerNormNoBias(cfg.d_model, eps=cfg.norm_eps)
        self.attn = BidirectionalAttention(cfg, is_global=self.is_global)
        self.mlp_norm = LayerNormNoBias(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = GeGLU(cfg.d_model, cfg.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        g_cos: torch.Tensor,
        g_sin: torch.Tensor,
        l_cos: torch.Tensor,
        l_sin: torch.Tensor,
        local_bias: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = x if self.attn_norm is None else self.attn_norm(x)
        cos, sin = (g_cos, g_sin) if self.is_global else (l_cos, l_sin)
        x = x + self.attn(h, cos, sin, local_bias=None if self.is_global else local_bias, attention_mask=attention_mask)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class PredictionHead(nn.Module):
    def __init__(self, cfg: TintypeConfig) -> None:
        super().__init__()
        self.dense = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.norm = LayerNormNoBias(cfg.d_model, eps=cfg.norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(F.gelu(self.dense(x)))


class TintypeModel(PreTrainedModel):
    """Native Bidirectional Masked Diffusion Transformer for parallel text developing and bridging."""

    config_class = TintypeConfig
    base_model_prefix = "tintype"

    def __init__(self, config: TintypeConfig) -> None:
        super().__init__(config)
        self.cfg = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.embed_norm = LayerNormNoBias(config.d_model, eps=config.norm_eps)
        self.layers = nn.ModuleList([TransformerBlock(config, i) for i in range(config.n_layers)])
        self.final_norm = LayerNormNoBias(config.d_model, eps=config.norm_eps)
        self.head = PredictionHead(config)
        self.decoder_bias = nn.Parameter(torch.zeros(config.vocab_size))

        self._build_buffers()
        self.post_init()

    def _build_buffers(self) -> None:
        g_cos, g_sin = _build_rope_cache(self.cfg.max_seq_len, self.cfg.head_dim, self.cfg.global_rope_theta)
        l_cos, l_sin = _build_rope_cache(self.cfg.max_seq_len, self.cfg.head_dim, self.cfg.local_rope_theta)
        pos = torch.arange(self.cfg.max_seq_len)
        half_win = self.cfg.local_attention // 2
        local_bias = torch.where(
            torch.abs(pos[:, None] - pos[None, :]) <= half_win,
            torch.zeros(self.cfg.max_seq_len, self.cfg.max_seq_len),
            torch.full((self.cfg.max_seq_len, self.cfg.max_seq_len), -1e9),
        ).unsqueeze(0).unsqueeze(0)
        self.register_buffer("g_cos", g_cos, persistent=False)
        self.register_buffer("g_sin", g_sin, persistent=False)
        self.register_buffer("l_cos", l_cos, persistent=False)
        self.register_buffer("l_sin", l_sin, persistent=False)
        self.register_buffer("local_bias", local_bias, persistent=False)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, LayerNormNoBias):
            nn.init.ones_(module.weight)
        elif module is self:
            g_cos, g_sin = _build_rope_cache(self.cfg.max_seq_len, self.cfg.head_dim, self.cfg.global_rope_theta)
            l_cos, l_sin = _build_rope_cache(self.cfg.max_seq_len, self.cfg.head_dim, self.cfg.local_rope_theta)
            pos = torch.arange(self.cfg.max_seq_len)
            half_win = self.cfg.local_attention // 2
            local_bias = torch.where(
                torch.abs(pos[:, None] - pos[None, :]) <= half_win,
                torch.zeros(self.cfg.max_seq_len, self.cfg.max_seq_len),
                torch.full((self.cfg.max_seq_len, self.cfg.max_seq_len), -1e9),
            ).unsqueeze(0).unsqueeze(0)
            self.g_cos.copy_(g_cos.to(self.g_cos.device, dtype=self.g_cos.dtype))
            self.g_sin.copy_(g_sin.to(self.g_sin.device, dtype=self.g_sin.dtype))
            self.l_cos.copy_(l_cos.to(self.l_cos.device, dtype=self.l_cos.dtype))
            self.l_sin.copy_(l_sin.to(self.l_sin.device, dtype=self.l_sin.dtype))
            self.local_bias.copy_(local_bias.to(self.local_bias.device, dtype=self.local_bias.dtype))

    def get_input_embeddings(self) -> nn.Embedding:
        return self.tok_embeddings

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.tok_embeddings = value

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pure tensor forward pass (also used directly for ONNX export)."""
        L = input_ids.shape[1]
        if L > self.cfg.max_seq_len:
            raise ValueError(f"Input length {L} exceeds Tintype max_seq_len ({self.cfg.max_seq_len}).")
        g_cos = self.g_cos[:L]
        g_sin = self.g_sin[:L]
        l_cos = self.l_cos[:L]
        l_sin = self.l_sin[:L]
        lb = self.local_bias[:, :, :L, :L]

        h = self.embed_norm(self.tok_embeddings(input_ids))
        for layer in self.layers:
            h = layer(h, g_cos, g_sin, l_cos, l_sin, lb, attention_mask=attention_mask)
        h = self.head(self.final_norm(h))
        return F.linear(h, self.tok_embeddings.weight, self.decoder_bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        return_dict: bool | None = True,
    ) -> MaskedLMOutput | tuple:
        del token_type_ids
        logits = self.forward_logits(input_ids, attention_mask=attention_mask)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.float().view(-1, self.cfg.vocab_size),
                labels.view(-1),
                ignore_index=-100,
            )
        if not return_dict:
            return (loss, logits) if loss is not None else (logits,)
        return MaskedLMOutput(loss=loss, logits=logits)

    @torch.no_grad()
    def develop_ids(
        self,
        canvas_ids: list[int],
        steps: int = 16,
        temperature: float = 0.52,
        top_p: float = 0.88,
        min_p: float = 0.06,
        repetition_penalty: float = 1.15,
        polish_waves: int = 4,
        seed: int | None = None,
        on_wave: Callable[[int, int, list[int], list[int], list[float]], None] | None = None,
    ) -> tuple[list[int], list[int]]:
        """Iteratively develop masked slots in parallel using left-leaning bidirectional margin
        scheduling with min-p filtering, followed by multi-token seam & low-confidence polish waves.
        """
        if len(canvas_ids) > self.cfg.max_seq_len:
            raise ValueError(
                f"Canvas length {len(canvas_ids)} exceeds max_seq_len ({self.cfg.max_seq_len})."
            )
        device = next(self.parameters()).device
        mask_id = self.cfg.mask_token_id
        v_lo = self.cfg.valid_vocab_start
        v_hi = self.cfg.valid_vocab_end
        ids = list(canvas_ids)
        L = len(ids)

        wave_map = [0 if t != mask_id else -1 for t in ids]
        conf_map = [1.0 if t != mask_id else 0.0 for t in ids]
        editable_positions = [i for i, t in enumerate(ids) if t == mask_id]
        total_masked = len(editable_positions)
        if total_masked == 0:
            return ids, wave_map

        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)
        else:
            gen.seed()

        actual_steps = max(1, min(steps, total_masked))
        actual_polish = max(0, polish_waves) if total_masked >= 4 else 0
        total_waves = actual_steps + actual_polish

        def _mask_invalid(logits_mat: torch.Tensor) -> None:
            if v_lo > 0:
                logits_mat[:, :v_lo] = -1e9
            if v_hi < self.cfg.vocab_size:
                logits_mat[:, v_hi:] = -1e9

        def _apply_rep_penalty(logits_mat: torch.Tensor, ref_ids: list[int]) -> None:
            if repetition_penalty <= 1.0:
                return
            counts: dict[int, int] = {}
            for t in ref_ids:
                if v_lo <= t < v_hi:
                    counts[t] = counts.get(t, 0) + 1
            if counts:
                c_idx = torch.tensor(list(counts.keys()), dtype=torch.long)
                pen = torch.tensor(
                    [
                        (1.04 ** min(c, 3)) if t < 400 else (repetition_penalty ** min(c, 4))
                        for t, c in counts.items()
                    ],
                    dtype=torch.float32,
                ).unsqueeze(0)
                sub = logits_mat[:, c_idx]
                logits_mat[:, c_idx] = torch.where(sub > 0, sub / pen, sub * pen)

        def _sample_pos(row: torch.Tensor, temp: float) -> tuple[int, float, float]:
            raw_probs = F.softmax(row, dim=-1)
            top2 = torch.topk(raw_probs, 2).values
            margin = float((top2[0] - top2[1]).item())
            if temp <= 1e-4:
                tok_id = int(torch.argmax(row).item())
            else:
                probs = F.softmax(row / temp, dim=-1)
                if min_p > 0.0:
                    p_max = probs.max()
                    probs = torch.where(probs >= p_max * min_p, probs, torch.zeros_like(probs))
                    probs = probs / probs.sum().clamp_min(1e-8)
                if top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True)
                    cum_p = torch.cumsum(sorted_p, dim=-1)
                    keep = (cum_p - sorted_p) < top_p
                    keep[0] = True
                    filtered = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
                    filtered = filtered / filtered.sum().clamp_min(1e-8)
                    pick = int(torch.multinomial(filtered, 1, generator=gen).item())
                    tok_id = int(sorted_idx[pick].item())
                else:
                    tok_id = int(torch.multinomial(probs, 1, generator=gen).item())
            return tok_id, float(raw_probs[tok_id].item()), margin

        # Phase A: Left-leaning bidirectional parallel margin unmasking (avoids mid-gap clause collisions)
        for wave in range(1, actual_steps + 1):
            masked_positions = [i for i, t in enumerate(ids) if t == mask_id]
            if not masked_positions:
                break

            x = torch.tensor([ids], dtype=torch.long, device=device)
            logits = self.forward_logits(x)[0].float().cpu()
            _mask_invalid(logits)
            _apply_rep_penalty(logits, ids)

            proposals: list[tuple[float, int, int, float]] = []
            for pos in masked_positions:
                row = logits[pos].clone()
                if pos > 0 and v_lo <= ids[pos - 1] < v_hi:
                    row[ids[pos - 1]] -= 2.5
                if pos + 1 < L and v_lo <= ids[pos + 1] < v_hi:
                    row[ids[pos + 1]] -= 2.5
                tok_id, conf, margin = _sample_pos(row, temperature)
                adj_left = 0.34 if (pos > 0 and ids[pos - 1] != mask_id) else 0.0
                adj_right = 0.14 if (pos + 1 < L and ids[pos + 1] != mask_id) else 0.0
                jitter = 0.0 if temperature <= 1e-4 else float(torch.rand(1, generator=gen).item()) * 0.015 * temperature
                score = margin + adj_left + adj_right + jitter
                proposals.append((score, pos, tok_id, conf))

            frac = wave / actual_steps
            target_remaining = 0 if wave == actual_steps else int(round(total_masked * (1.0 - frac)))
            n_to_commit = len(masked_positions) if wave == actual_steps else max(1, len(masked_positions) - target_remaining)

            proposals.sort(key=lambda item: item[0], reverse=True)
            for _, pos, tok_id, conf in proposals[:n_to_commit]:
                ids[pos] = tok_id
                wave_map[pos] = wave
                conf_map[pos] = min(1.0, max(0.0, conf))

            if on_wave is not None:
                on_wave(wave, total_waves, list(ids), list(wave_map), list(conf_map))

        # Phase B: Multi-token seam polish (first half) + single-token low-confidence polish (second half)
        span_waves = actual_polish // 2 if total_masked >= 8 else 0
        for p_idx in range(1, actual_polish + 1):
            wave = actual_steps + p_idx
            x = torch.tensor([ids], dtype=torch.long, device=device)
            logits_full = self.forward_logits(x)[0].float().cpu()
            _mask_invalid(logits_full)
            probs_full = F.softmax(logits_full, dim=-1)

            pos_probs: dict[int, float] = {}
            for pos in editable_positions:
                p_cur = float(probs_full[pos, ids[pos]].item())
                if (pos > 0 and ids[pos] == ids[pos - 1]) or (pos + 1 < L and ids[pos] == ids[pos + 1]):
                    p_cur *= 0.05
                pos_probs[pos] = p_cur

            polish_temp = max(0.0, temperature * (0.60 if p_idx <= span_waves else 0.45))

            if p_idx <= span_waves:
                # Remask the lowest-probability contiguous 2-token seam span and fill left-to-right
                pair_scores = []
                editable_set = set(editable_positions)
                for pos in editable_positions:
                    if (pos + 1) in editable_set:
                        pair_scores.append((pos_probs[pos] * pos_probs[pos + 1], pos))
                if not pair_scores:
                    continue
                pair_scores.sort(key=lambda item: item[0])
                span_start = pair_scores[0][1]
                span_positions = [span_start, span_start + 1]
                masked_ids = list(ids)
                for sp in span_positions:
                    masked_ids[sp] = mask_id
                for sp in span_positions:
                    x_m = torch.tensor([masked_ids], dtype=torch.long, device=device)
                    logits_m = self.forward_logits(x_m)[0].float().cpu()
                    _mask_invalid(logits_m)
                    _apply_rep_penalty(logits_m, masked_ids)
                    row = logits_m[sp].clone()
                    if sp > 0 and v_lo <= masked_ids[sp - 1] < v_hi:
                        row[masked_ids[sp - 1]] -= 2.5
                    if sp + 1 < L and v_lo <= masked_ids[sp + 1] < v_hi:
                        row[masked_ids[sp + 1]] -= 2.5
                    tok_id, conf, _ = _sample_pos(row, polish_temp)
                    masked_ids[sp] = tok_id
                    ids[sp] = tok_id
                    wave_map[sp] = wave
                    conf_map[sp] = min(1.0, max(0.0, conf))
            else:
                scored = sorted((p_cur, pos) for pos, p_cur in pos_probs.items())
                n_remask = max(1, int(round(total_masked * 0.16)))
                chosen_pos: list[int] = []
                chosen_set: set[int] = set()
                for _, pos in scored:
                    if (pos - 1) in chosen_set or (pos + 1) in chosen_set:
                        continue
                    chosen_pos.append(pos)
                    chosen_set.add(pos)
                    if len(chosen_pos) >= n_remask:
                        break
                if not chosen_pos:
                    break

                masked_ids = list(ids)
                for pos in chosen_pos:
                    masked_ids[pos] = mask_id

                x_m = torch.tensor([masked_ids], dtype=torch.long, device=device)
                logits_m = self.forward_logits(x_m)[0].float().cpu()
                _mask_invalid(logits_m)
                _apply_rep_penalty(logits_m, masked_ids)

                for pos in chosen_pos:
                    row = logits_m[pos].clone()
                    if pos > 0 and v_lo <= ids[pos - 1] < v_hi:
                        row[ids[pos - 1]] -= 2.5
                    if pos + 1 < L and v_lo <= ids[pos + 1] < v_hi:
                        row[ids[pos + 1]] -= 2.5
                    tok_id, conf, _ = _sample_pos(row, polish_temp)
                    ids[pos] = tok_id
                    wave_map[pos] = wave
                    conf_map[pos] = min(1.0, max(0.0, conf))

            if on_wave is not None:
                on_wave(wave, total_waves, list(ids), list(wave_map), list(conf_map))

        return ids, wave_map
