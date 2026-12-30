"""Verify 100% bit-exact parity between Python `tokenizers` and browser `web/tokenizer.js` via Node.js."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer


TEST_SENTENCES = [
    "The rain stopped just before midnight.",
    "\"Wait,\" she whispered, \"don't open that door—not yet.\"",
    "I've never seen a harbor quite so still, haven't you?",
    "Line one.\n\nLine two with\ttabs and 12345 numbers!",
    "   Leading spaces and trailing spaces   ",
    "The lantern flickered once... then darkness swallowed the quay.",
    "It's a quiet, strange, silver-plated morning in October.",
]


def test_js_python_tokenizer_parity(tok_path: str = "artifacts/data/tokenizer/tokenizer.json") -> None:
    p = Path(tok_path)
    assert p.exists(), f"Tokenizer not found at {p}"
    py_tok = Tokenizer.from_file(str(p))

    node_script = """
    import fs from 'fs';
    import { TintypeTokenizer } from './docs/tokenizer.js';
    const [tokPath, payload] = process.argv.slice(1);
    const tokJson = JSON.parse(fs.readFileSync(tokPath, 'utf8'));
    const sentences = JSON.parse(payload);
    const tok = new TintypeTokenizer(tokJson);
    const results = sentences.map(s => {
      const ids = tok.encode(s);
      const dec = tok.decode(ids);
      return { ids, dec };
    });
    console.log(JSON.stringify(results));
    """

    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script, str(p), json.dumps(TEST_SENTENCES)],
        capture_output=True,
        text=True,
        check=True,
    )
    js_results = json.loads(proc.stdout)

    for s, js_res in zip(TEST_SENTENCES, js_results):
        py_ids = py_tok.encode(s, add_special_tokens=False).ids
        py_dec = py_tok.decode(py_ids, skip_special_tokens=True)
        assert js_res["ids"] == py_ids, (
            f"Encode mismatch on {s!r}:\n  PY: {py_ids}\n  JS: {js_res['ids']}"
        )
        assert js_res["dec"] == py_dec == s, (
            f"Decode mismatch on {s!r}:\n  PY: {py_dec!r}\n  JS: {js_res['dec']!r}"
        )
    print(f"JS <-> Python tokenizer exact parity passed on {len(TEST_SENTENCES)}/{len(TEST_SENTENCES)} test cases!")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "artifacts/data/tokenizer/tokenizer.json"
    test_js_python_tokenizer_parity(path)
