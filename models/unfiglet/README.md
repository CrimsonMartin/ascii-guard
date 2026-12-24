---
license: mit
library_name: pytorch
language:
- en
tags:
- ascii-art
- figlet
- ocr
- text-recognition
- ctc
metrics:
- exact_match
- cer
inference: false
---

# unfiglet — English FIGlet banner reader

**Michael Folz · ASCII Guard project · 762,748 parameters · PyTorch**

A text search for `hello world` misses this banner:

```text
 _          _ _                            _     _
| |__   ___| | | ___   __      _____  _ __| | __| |
| '_ \ / _ \ | |/ _ \  \ \ /\ / / _ \| '__| |/ _` |
| | | |  __/ | | (_) |  \ V  V / (_) | |  | | (_| |
|_| |_|\___|_|_|\___/    \_/\_/ \___/|_|  |_|\__,_|
```

unfiglet reads the characters directly and returns `hello world`. It needs the line breaks and spaces, but no screenshot, font label or dictionary. Both example words occurred in training.

## Intended use

Use this model to add searchable text to collections of short FIGlet banners. Keep the banner alongside the transcription: `clay` and `day` can produce identical output in the `mini` font.

The model was trained on **one or two lowercase English words** of 3–10 letters each in **48 fonts** (see `config.json`). Its alphabet is `a`–`z` and space. It cannot return digits, punctuation or capitalisation. It has not been validated on unfamiliar fonts, paragraphs, edited pastes or pictures.

## Run locally

Download the model repository, review `model.py`, and install PyTorch and `safetensors`. Run this snippet from the downloaded directory. The example uses the banner above, supplied as `example.txt`. This is a custom PyTorch module, not a Transformers pipeline.

```python
from pathlib import Path
from model import read_banner

print(read_banner(Path('example.txt').read_text(encoding='utf-8')))
# hello world
```

The example loader accepts printable ASCII and line breaks. It rejects inputs larger than 12 rows by 184 columns rather than silently clipping them. A 16 × 192 grid leaves room for the margins used in training.

## Evaluation

We split the vocabulary before rendering. Test words were absent from training and validation; **all test fonts were seen in training**. Exact match includes spaces. Character error rate (CER) is total edits divided by total target characters.

| Generated test input | Exact / total | Exact match | CER |
|---|---:|---:|---:|
| One word | 4,411 / 4,467 | 98.75% | 0.0024 |
| Two words | 3,560 / 3,725 | 95.57% | 0.0048 |
| Combined | 7,971 / 8,192 | 97.30% | 0.0040 |

Sampling with replacement yielded 7,964 distinct test grids. Three fonts accounted for 150 of 221 errors: `italic` (92/170 correct), `straight` (135/170) and `mini` (155/192). See `test.json` for all fonts. These results describe one training run and a synthetic distribution, not arbitrary real-world banners.

## Training and provenance

- pyfiglet 1.0.4 rendered words from the filtered [Google 10,000 English](https://github.com/first20hours/google-10000-english) US no-swears list. The split contained 6,927 training, 883 validation and 919 test words. Pairs were sampled, not taken from natural sentences.
- A convolutional network reads across the character grid. The decoder uses greedy CTC without word correction. Training used seed 20261217, AdamW, 10 epochs, 655,360 examples and one RTX A4500. Epoch 9 had the lowest validation CER.
- `model.safetensors` contains the selected inference tensors only. Source checkpoint SHA-256: `394ec290e0bbc21041ab3b0f46b91eae5af45227ec8f227019bda2af6776aeaf`. The converted file has its own digest in `SHA256SUMS`.

## Attribution and terms

Michael Folz, *ASCII Guard: Reading Words and Pictures Drawn with Text*, Section 2 and Appendix A.

The [MIT License](LICENSE) covers the model weights and accompanying Python code. Third-party fonts, word lists and dependencies retain their own terms.
