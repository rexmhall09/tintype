# Tintype

A family of parallel text-diffusion models for creative writing, poetry, and technical prose.

Instead of writing left to right one word at a time, Tintype starts from drifting random words and develops the whole passage in parallel waves.

- **Try it live:** [tintype.rexmhall.com](https://tintype.rexmhall.com) (runs locally in your browser, no server)
- **Models on Hugging Face:** [Pocket (150M)](https://huggingface.co/rexmhall09/tintype-pocket) · [Portrait (396M)](https://huggingface.co/rexmhall09/tintype-portrait) · [Folio (1.0B)](https://huggingface.co/rexmhall09/tintype-folio)

## Models

| Model | Parameters | Best For | Hugging Face |
| :--- | :--- | :--- | :--- |
| **Tintype Pocket** | 150M | Fast browser & phone runs, lightweight CPU | [rexmhall09/tintype-pocket](https://huggingface.co/rexmhall09/tintype-pocket) |
| **Tintype Portrait** | 396M | Desktop browser & local creative writing | [rexmhall09/tintype-portrait](https://huggingface.co/rexmhall09/tintype-portrait) |
| **Tintype Folio** | 1.0B | Desktop browser & highest quality local PyTorch / Apple Silicon / CUDA | [rexmhall09/tintype-folio](https://huggingface.co/rexmhall09/tintype-folio) |

## What you can do with it

- **Highlight and edit in context:** Select any part of your draft to continue after it, rewrite just the selection, or expand between its edges while keeping the rest of your text in context. You can also start a fresh plate from just the highlighted passage.
- **Pin and bridge:** Lock a start, middle, and ending with `[...]` blanks and let Tintype connect them.
- **Wash and re-develop:** Drag across words on a developed plate to dissolve them back into noise and rewrite just that patch.
- **Run anywhere:** Works in PyTorch (CPU, Apple Silicon, CUDA) and directly in the browser via 4-bit quantized ONNX across all three sizes (`Pocket`, `Portrait`, and `Folio`).

## Run locally

```bash
git clone https://github.com/rexmhall09/tintype
cd tintype
pip install -e .
```

### Web UI

```bash
python app.py
```

### Python / PyTorch

```python
from tintype import Tintype

# Load "pocket", "portrait", or "folio" (or any local path / HF repo ID)
tt = Tintype.from_pretrained("folio")

print(tt.bridge(
    "The rain stopped just before midnight.",
    "Only the brass key remained on the table.",
    gap_tokens=32,
))
```

Or with `[...]` blanks anywhere in your draft:

```python
print(tt.develop(
    "First, the clock stopped. [20] Later, the fog rolled in. [24] By morning, the street was empty."
))
```

### Terminal CLI

```bash
python -m tintype.cli --model portrait "We arrived at the observatory before dawn, [24] and neither of us mentioned the letter again."
```

### Direct Hugging Face Transformers

Works with both `transformers` 4.x and 5.x without installing this repo:

```python
from transformers import AutoModel
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

repo = "rexmhall09/tintype-portrait"
model = AutoModel.from_pretrained(repo, trust_remote_code=True).eval()
tokenizer = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))

# [CLS] = 50281, [SEP] = 50282, [MASK] = 50284
canvas = (
    [50281]
    + tokenizer.encode("The lantern flickered once.", add_special_tokens=False).ids
    + [50284] * 24
    + tokenizer.encode(" Then silence.", add_special_tokens=False).ids
    + [50282]
)
ids, _ = model.develop_ids(canvas, steps=16, temperature=0.52)
print(tokenizer.decode(ids[1:-1], skip_special_tokens=True))
```

## License

Apache-2.0
