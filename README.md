# ASCII Guard

**[Read the six-page paper (PDF)](ASCII-Guard.pdf)** · [LaTeX source](paper/main.tex) · [MIT license](LICENSE)

A comment can spell a word in punctuation, draw a picture, or do both. ASCII Guard asks two questions about those same rows of text: *What does the lettering say? What does the drawing show?*

This is Michael Folz's **v0.1 research snapshot**. It includes two independent PyTorch models, their selected inference weights, model cards, evaluation summaries and the paper. Neither model needs a screenshot.

| Model | What it does | Hugging Face |
|---|---|---|
| [unfiglet](models/unfiglet/) | Reads one or two lowercase English words in 48 supported FIGlet fonts | [CrimsonMartin/unfiglet](https://huggingface.co/CrimsonMartin/unfiglet) |
| [ASCII Guard v2](models/ascii-guard-v2/) | Distinguishes character renderings of chihuahuas from muffins | [CrimsonMartin/ascii-guard-v2](https://huggingface.co/CrimsonMartin/ascii-guard-v2) |

## Try the models

Install [Git LFS](https://git-lfs.com/) and Docker, then run:

```sh
git lfs install
git clone https://github.com/CrimsonMartin/ascii-guard.git
cd ascii-guard
git lfs pull
docker build -t ascii-guard:v0.1 .
docker run --rm --network none --read-only --cap-drop ALL ascii-guard:v0.1
```

The CPU smoke test verifies both bundles, reads the included `hello world` example and runs a shape check on the picture model. It does not repeat the research evaluation. No GPU or network access is needed at runtime. If a ZIP download contains small text pointers instead of weights, use the Git LFS checkout above or download the matching SafeTensors files from Hugging Face.

For Python examples, see the [banner reader card](models/unfiglet/README.md) and [picture classifier card](models/ascii-guard-v2/README.md). Run each example from its own model directory. The two checkpoints are not interchangeable.

## What we measured

**Lettering.** The reader matched 7,971 of 8,192 generated test banners exactly (97.30%). We held out words, not fonts. Three fonts accounted for 150 of the 221 errors. The model cannot return digits, punctuation or capitalisation. [Test counts by font](models/unfiglet/test.json)

**Pictures.** We chose two harmless subjects that can look surprisingly alike. At a threshold chosen on validation, v2 recognised 2,607 of 4,290 chihuahua renderings (60.77%) and misclassified 19 of 3,990 muffin renderings (0.48%). These were ten renderings each of 828 photographs. [Evaluation summary](models/ascii-guard-v2/results.json)

The motivation was moderation of text-only comments. The experiments used generated art, not live platform traffic. Neither model identifies explicit material or decides what a platform should allow. The picture classifier has no “neither” class.

## Paper and release scope

With pdfLaTeX and BibTeX installed, `make paper` builds `paper/main.pdf`. The paper describes the experiments and their limits. This public snapshot contains inference code and aggregate results, not the private research history, training snapshots, raw photographs or full training environment. See [CITATION.cff](CITATION.cff) to cite this release.

The original code, model weights and accompanying documentation are available under the [MIT License](LICENSE). Third-party works, fonts, datasets and dependencies retain their own terms.
