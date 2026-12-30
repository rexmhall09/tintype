"""End-to-end verification of the Tintype release (PyTorch HF, determinism, re-roll, docs site, quantized ONNX)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from tintype import Tintype


def _find_onnx(directory: Path) -> Path:
    candidates = sorted(directory.glob("tintype_*.onnx"))
    assert candidates, f"No tintype_*.onnx found in {directory}"
    return candidates[0]


def test_hf_model_release(model_dir: str | None = None) -> None:
    if model_dir is None:
        model_dir = "release/pocket" if Path("release/pocket/model.safetensors").exists() else "release/model"
    p = Path(model_dir)
    for req in [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "configuration_tintype.py",
        "modeling_tintype.py",
        "README.md",
    ]:
        assert (p / req).exists(), f"Missing required release file: {p / req}"
    onnx_file = _find_onnx(p)
    print(f"Found release ONNX: {onnx_file.name} ({onnx_file.stat().st_size / 1e6:.2f} MB)")

    # 1. Verify Hugging Face AutoModel + AutoTokenizer standard forward pass
    cfg = AutoConfig.from_pretrained(str(p), trust_remote_code=True)
    hf_model = AutoModel.from_pretrained(str(p), trust_remote_code=True).eval()
    hf_tok = AutoTokenizer.from_pretrained(str(p))
    enc = hf_tok("The rain stopped just before midnight.", return_tensors="pt")
    with torch.no_grad():
        out = hf_model(**enc)
    assert out.logits.shape[-1] == cfg.vocab_size
    assert torch.isfinite(out.logits).all()
    print(f"HF AutoModel + AutoTokenizer OK! logits={tuple(out.logits.shape)}")

    # 2. Verify high-level Tintype API, greedy determinism across seeds, and unseeded re-roll diversity
    tt = Tintype.from_pretrained(str(p), device="cpu")
    g1 = tt.bridge("The rain stopped.", "Only the key remained.", gap_tokens=12, steps=8, temperature=0.0, seed=1)
    g2 = tt.bridge("The rain stopped.", "Only the key remained.", gap_tokens=12, steps=8, temperature=0.0, seed=99)
    assert g1 == g2, f"Greedy temperature=0 must be deterministic across seeds:\n  {g1}\n  {g2}"

    unseeded = {
        tt.bridge("The rain stopped.", "Only the key remained.", gap_tokens=12, steps=8, temperature=0.85)
        for _ in range(3)
    }
    assert len(unseeded) >= 2, "Unseeded runs with temperature=0.85 should produce varied outputs!"

    t0 = time.time()
    bridge = tt.bridge(
        "The rain stopped just before midnight.",
        "Only the brass key remained on the table.",
        gap_tokens=24,
        steps=14,
        temperature=0.72,
        seed=42,
    )
    dt = time.time() - t0
    assert "The rain stopped just before midnight." in bridge
    assert "Only the brass key remained on the table." in bridge
    assert "░" not in bridge
    print(f"Tintype.bridge (CPU, 14+2 waves) OK in {dt:.2f}s:\n  {bridge}")


def test_docs_site_and_onnx(docs_dir: str = "docs") -> None:
    p = Path(docs_dir)
    for req in [
        "CNAME",
        "index.html",
        "style.css",
        "app.js",
        "tokenizer.js",
        "model/tokenizer.json",
        "model/config.json",
    ]:
        assert (p / req).exists(), f"Missing docs file: {p / req}"

    assert (p / "CNAME").read_text(encoding="utf-8").strip() == "tintype.rexmhall.com"
    cfg = json.loads((p / "model/config.json").read_text(encoding="utf-8"))
    vocab_size = int(cfg["vocab_size"])
    min_tok = int(cfg.get("valid_vocab_start", 2))
    max_tok = int(cfg.get("valid_vocab_end", vocab_size))

    onnx_path = _find_onnx(p / "model")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for L in [24, 64, 128]:
        inp = np.random.randint(min_tok, max_tok, size=(1, L), dtype=np.int64)
        t0 = time.time()
        logits = sess.run(["logits"], {"input_ids": inp})[0]
        ms = (time.time() - t0) * 1000.0
        assert logits.shape == (1, L, vocab_size)
        assert np.all(np.isfinite(logits))
        print(f"ONNX dynamic L={L:3d}: {ms:5.1f} ms/wave ({onnx_path.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    test_hf_model_release()
    test_docs_site_and_onnx()
    print("ALL RELEASE SMOKE TESTS PASSED!")
