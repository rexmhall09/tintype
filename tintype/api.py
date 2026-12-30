"""Clean high-level Python API for Tintype (CPU, Apple Silicon MPS, and CUDA)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from tokenizers import Tokenizer

from .modeling_tintype import TintypeModel


_CLOSING_PUNCT_RE = re.compile(r"^[\s.,!?;:)\]}\u2014-]")
_CONTRACTION_RE = re.compile(r"^'(?:s|t|re|ve|m|ll|d)\b", re.IGNORECASE)


@dataclass
class DevelopFrame:
    """One wave snapshot during parallel text development."""

    wave: int
    total_waves: int
    text: str
    tokens: list[str]
    wave_map: list[int]  # 0 = pinned by user, >=1 = wave it settled, -1 = still developing


def _pick_device(device: str | None) -> str:
    if device is not None and device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _looks_like_local_path(target: str) -> bool:
    return (
        target.startswith(("./", "../", "/", "~"))
        or target.endswith("/")
        or "\\" in target
        or target.count("/") != 1
    )


MODEL_ALIASES = {
    "pocket": "rexmhall09/tintype-pocket",
    "portrait": "rexmhall09/tintype-portrait",
    "folio": "rexmhall09/tintype-folio",
}


class Tintype:
    """High-level interface for developing, bridging, and rewriting text with Tintype."""

    def __init__(self, model: TintypeModel, tokenizer: Tokenizer, device: str = "cpu") -> None:
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device
        self.config = model.cfg

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo: str | Path = "portrait",
        device: str = "auto",
        dtype: torch.dtype | None = None,
        revision: str | None = None,
        token: str | bool | None = None,
    ) -> "Tintype":
        """Load Tintype from a shorthand ('pocket', 'portrait', 'folio'), local directory, or Hugging Face repo."""
        dev = _pick_device(device)
        raw = MODEL_ALIASES.get(str(path_or_repo).strip().lower(), str(path_or_repo))
        p = Path(raw).expanduser()

        if p.exists():
            if not p.is_dir() or not (p / "tokenizer.json").exists():
                raise FileNotFoundError(
                    f"Local Tintype directory is missing tokenizer.json: {p}"
                )
            model = TintypeModel.from_pretrained(str(p))
            tokenizer = Tokenizer.from_file(str(p / "tokenizer.json"))
        elif _looks_like_local_path(raw):
            raise FileNotFoundError(f"Local Tintype model directory not found: {p}")
        else:
            from huggingface_hub import hf_hub_download

            model = TintypeModel.from_pretrained(raw, revision=revision, token=token)
            tok_file = hf_hub_download(
                repo_id=raw, filename="tokenizer.json", revision=revision, token=token
            )
            tokenizer = Tokenizer.from_file(tok_file)

        if dtype is not None:
            model = model.to(dtype=dtype)
        return cls(model, tokenizer, device=dev)

    def _is_special(self, tok_id: int) -> bool:
        return tok_id in (
            self.config.bos_token_id,
            self.config.eos_token_id,
            self.config.pad_token_id,
            self.config.mask_token_id,
        ) or tok_id < self.config.valid_vocab_start or tok_id >= 50277

    def _decode_piece(self, tok_id: int) -> str:
        if tok_id == self.config.mask_token_id:
            return "░"
        if self._is_special(tok_id):
            return ""
        return self.tokenizer.decode([tok_id], skip_special_tokens=False)

    def _decode_ids(self, ids: list[int]) -> str:
        mask_id = self.config.mask_token_id
        parts: list[str] = []
        buf: list[int] = []
        for t in ids:
            if t == mask_id:
                if buf:
                    parts.append(self.tokenizer.decode(buf, skip_special_tokens=True))
                    buf.clear()
                parts.append("░")
            elif not self._is_special(t):
                buf.append(t)
        if buf:
            parts.append(self.tokenizer.decode(buf, skip_special_tokens=True))
        return "".join(parts)

    def build_canvas(self, segments: list[str | int], add_special: bool = True) -> list[int]:
        """Build a token canvas (`[CLS] ... [SEP]`) from alternating pinned strings and integer blank lengths."""
        max_len = self.config.max_seq_len
        budget = max_len - (2 if add_special else 0)
        n = len(segments)

        encoded_parts: list[list[int] | int] = []
        pinned_total = 0
        gap_total = 0

        for i, seg in enumerate(segments):
            if isinstance(seg, int):
                g = max(0, seg)
                encoded_parts.append(g)
                gap_total += g
            elif seg:
                s = seg
                if i + 1 < n and isinstance(segments[i + 1], int):
                    s = s.rstrip(" ")
                if i > 0 and isinstance(segments[i - 1], int) and s:
                    if not _CLOSING_PUNCT_RE.match(s) and not _CONTRACTION_RE.match(s):
                        if s[0] not in ("\"", "'") or (len(s) > 1 and s[1].isalnum()):
                            s = " " + s
                if s:
                    toks = self.tokenizer.encode(s, add_special_tokens=False).ids
                    toks = [t for t in toks if not self._is_special(t)]
                    encoded_parts.append(toks)
                    pinned_total += len(toks)

        if pinned_total > budget:
            raise ValueError(
                f"Pinned text uses {pinned_total} tokens, which exceeds Tintype's {budget}-token limit."
            )

        remaining_for_gaps = budget - pinned_total
        bos_id = self.config.bos_token_id
        eos_id = self.config.eos_token_id
        mask_id = self.config.mask_token_id
        ids: list[int] = [bos_id] if add_special else []
        if gap_total > remaining_for_gaps and gap_total > 0:
            scale = remaining_for_gaps / gap_total
            left = remaining_for_gaps
            for part in encoded_parts:
                if isinstance(part, int):
                    g = min(left, max(1 if left > 0 and part > 0 else 0, int(round(part * scale))))
                    ids.extend([mask_id] * g)
                    left -= g
                else:
                    ids.extend(part)
        else:
            for part in encoded_parts:
                if isinstance(part, int):
                    ids.extend([mask_id] * part)
                else:
                    ids.extend(part)
        if add_special:
            ids.append(eos_id)
        return ids[:max_len]

    def develop(
        self,
        segments: list[str | int] | str,
        gap_tokens: int = 32,
        steps: int = 16,
        temperature: float = 0.52,
        top_p: float = 0.88,
        min_p: float = 0.06,
        repetition_penalty: float = 1.15,
        polish_waves: int = 4,
        seed: int | None = None,
        on_frame: Callable[[DevelopFrame], None] | None = None,
    ) -> str:
        """Develop a passage from pinned anchors and blank gaps."""
        if isinstance(segments, str):
            parsed = _parse_template(segments, default_gap=gap_tokens)
            canvas = self.build_canvas(parsed, add_special=True)
        else:
            canvas = self.build_canvas(segments, add_special=True)

        bos_id = self.config.bos_token_id
        eos_id = self.config.eos_token_id

        def _strip_edges(seq: list[int], wmap: list[int]) -> tuple[list[int], list[int]]:
            lo = 1 if seq and seq[0] == bos_id else 0
            hi = len(seq) - 1 if len(seq) > lo and seq[-1] == eos_id else len(seq)
            return seq[lo:hi], wmap[lo:hi]

        def _cb(wave: int, total: int, cur_ids: list[int], wmap: list[int], _cmap: list[float]) -> None:
            if on_frame is not None:
                disp_ids, disp_wmap = _strip_edges(cur_ids, wmap)
                on_frame(
                    DevelopFrame(
                        wave=wave,
                        total_waves=total,
                        text=self._decode_ids(disp_ids),
                        tokens=[self._decode_piece(t) for t in disp_ids],
                        wave_map=disp_wmap,
                    )
                )

        final_ids, final_wmap = self.model.develop_ids(
            canvas,
            steps=steps,
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            polish_waves=polish_waves,
            seed=seed,
            on_wave=_cb if on_frame is not None else None,
        )
        disp_ids, _ = _strip_edges(final_ids, final_wmap)
        return self._decode_ids(disp_ids)

    def bridge(
        self,
        prefix: str,
        suffix: str,
        gap_tokens: int = 32,
        steps: int = 16,
        temperature: float = 0.52,
        top_p: float = 0.88,
        min_p: float = 0.06,
        repetition_penalty: float = 1.15,
        polish_waves: int = 4,
        seed: int | None = None,
        on_frame: Callable[[DevelopFrame], None] | None = None,
    ) -> str:
        """Connect `prefix` to `suffix` across a blank gap."""
        return self.develop(
            [prefix, gap_tokens, suffix],
            steps=steps,
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            polish_waves=polish_waves,
            seed=seed,
            on_frame=on_frame,
        )


def _parse_template(text: str, default_gap: int = 32) -> list[str | int]:
    """Parse `[...]` or `[24]` blank markers inside a writing draft."""
    pat = re.compile(r"\[\s*(?:\.\.\.|(\d+))\s*\]")
    if not pat.search(text):
        return [text, default_gap]
    out: list[str | int] = []
    last = 0
    for m in pat.finditer(text):
        chunk = text[last : m.start()]
        if chunk:
            out.append(chunk)
        gap = int(m.group(1)) if m.group(1) else default_gap
        out.append(gap)
        last = m.end()
    tail = text[last:]
    if tail:
        out.append(tail)
    return out
