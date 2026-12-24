---
license: mit
library_name: pytorch
tags:
- ascii-art
- character-grid
- binary-classification
- computer-vision
metrics:
- roc_auc
- recall
inference: false
---

# ASCII Guard v2 — Chihuahua or muffin in character art?

**Michael Folz · 1,412,705 parameters · PyTorch**

How much of a photograph can you still recognise once it's drawn in text? This model takes one character grid and distinguishes **chihuahuas** from **muffins**. It sees neither the photograph nor the converter name.

## What this experiment means

The project began with a question about visual content in text-only comments. We chose two harmless subjects that sometimes look alike so we could study recognition without using explicit imagery. **This model does not detect explicit content, determine policy violations or assess whether a post is safe.** Neither label represents a violation. Each platform sets its own rules.

Use it for research on these two categories in converted photographs. Do not use it to remove posts or make decisions about users. It has no “neither” class. Its response to other subjects, handwritten character art, ordinary text and unfamiliar converters is unvalidated.

## Run locally

Download this model repository, review `model.py`, then install PyTorch and `safetensors`. Run from that directory with a UTF-8 file containing a single, whitespace-preserving character rendering of a muffin or chihuahua. This is a custom PyTorch model, not a Transformers pipeline. Do not pass a JPEG or PNG.

```python
from pathlib import Path
from model import classify_grid

result = classify_grid(Path('picture.txt').read_text(encoding='utf-8'))
print(result)
```

The loader centres a grid of up to 64 rows × 128 columns and rejects unknown symbols. Use the full centred grid for exact reproduction. The result includes a raw logit, not a calibrated probability. A logit strictly greater than `5.787228584289551` gives the positive label `chihuahua`; otherwise the result is `muffin`. The threshold is part of this specific experiment.

## Results

We chose a single cutoff using validation negatives, targeting at most 1% false positives. We froze it before scoring the test renderings.

| Test metric | Result | 95% interval |
|---|---:|---:|
| False-positive rate | 19 / 3,990 = 0.48% | 0.20–0.83% |
| Recall | 2,607 / 4,290 = 60.77% | 57.32–64.08% |
| ROC AUC | 0.9688 | — |
| Standardised partial AUC through 1% FPR | 0.7862 | — |

The low false-positive rate comes at a cost: the model missed 1,683 chihuahua renderings. We bootstrapped whole photographs within class 2,000 times. Ten renderings of a photo are correlated; 8,280 renderings represent **828 test photographs**. Intervals condition on the trained model and cutoff. This test set had been used for prior experiments, and all rendering modes were seen in training. See `results.json` for per-mode results.

## Data and training

- [Samuel Cortinhas, Muffin vs Chihuahua](https://www.kaggle.com/datasets/samuelcortinhas/muffin-vs-chihuahua-image-classification). After duplicate grouping and filtering, we split 5,515 source photographs into 3,860 training, 827 validation and 828 test photos. Labels describe the source even if the rendering obscures it.
- Ten modes: shade, blocks, line, braille, three Chafa modes, jp2a, ascii-magic and img2txt. Two views per training photo per mode gave 77,200 cached grids. Validation and test used one view per mode. No converter metadata or multiple views are required for a decision.
- Trainable glyph embeddings initialised with 4 × 8 bitmaps feed four residual stages and a binary head. No transcription weights are needed. Training used AdamW, 16 epochs, seed 20260907 and one RTX A4500. Epoch 10 maximised validation standardised partial ROC AUC through 1% FPR.
- Source checkpoint SHA-256: `7fdcc1bd7593d65e00da9cf1ffd4319b2baa6bbf69c3a788be58e02c4d6567d9`. The inference-only `model.safetensors` has its own digest in `SHA256SUMS`.

## Attribution and terms

Michael Folz, *ASCII Guard: Reading Words and Pictures Drawn with Text*, Section 3 and Appendix B.

The [MIT License](LICENSE) covers the model weights and accompanying Python code. Third-party photographs, fonts and dependencies retain their own terms.
