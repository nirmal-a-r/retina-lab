# Retina Lab | Diabetic retinopathy grading 

[**Try the live demo**](https://retina-lab-rosy.vercel.app) · Select **Sample 02** or any of the other 11 public photos to run the model in your browser. The first run downloads 59.9 MB.

[![Verify grading bench](https://github.com/nirmal-a-r/retina-lab/actions/workflows/verify.yml/badge.svg)](https://github.com/nirmal-a-r/retina-lab/actions/workflows/verify.yml)

**If you could review only 36 of 366 retinal photographs, which ones would you check first?**

Retina Lab lets you run a five-grade model on your own device and explore that question on a held-out dataset. The browser model matched **313 of 366** reference grades, yet it recognized just **6 of 20 severe cases**. The interactive error analysis lets you see where those misses went and test two ways of choosing scans for a second look.

[Quick start](#quick-start) · [Explore the errors](#review-experiment) · [Compare models](#results) · [Mobile preview](docs/mobile.png) · [Training guide](research/README.md)

![Retina Lab grading bench with a public retinal photograph, attention loupe, grade scores and filmstrip](docs/desktop.png)

> **Research demo only.** The scores are uncalibrated. The model cannot tell whether an image is suitable for grading and has no external clinical validation. Use the public examples to explore its behavior.

## Quick start

Install Node.js 22 or 24 and run these commands from the folder containing `package.json`.

~~~sh
npm ci
npm run build
npm run preview
~~~

Open `http://127.0.0.1:4173` while the preview server is running. The [build script](scripts/build.cjs) joins three model parts and verifies their SHA-256 digest on a fresh checkout. The browser downloads the 59.9 MB model on demand and caches it when available. Inference runs locally without a Python server, GPU or API key.

1. **Bench** — Select [1.jpg](1.jpg) and [0.jpg](0.jpg) from the project folder. These public National Eye Institute examples are separate from APTOS. Switch to **Attention** and move the loupe or divider.
2. **Pipeline** — Follow a pixel through resizing and contrast enhancement. Compare the five model scores.
3. **Results** — Find reference grade 4, prediction 2. The browser model assigned moderate disease to 11 of the 29 proliferative cases.
4. **Errors** — Switch the review budget between 10% and 20%. Watch how many large errors remain outside the queue.
5. **Loss lab** — Change a teacher logit. Only the distillation component should change among the three loss terms.

## Review experiment

A low winning score tells you that the model has competing answers. It says little about how far apart those answers are. Consider two predictions that both give grade 0 a score of 0.6. If the remaining 0.4 sits on grade 1, the expected distance from the winning grade is 0.4. If it sits on grade 4, that distance rises to 1.6.

The **Errors** view ranks the browser model’s predictions by either the lowest winning score or the largest expected grade distance. It then counts how many errors of at least two grades appeared in the selected rows.

| Images reviewed | Lowest winning score | Largest expected distance |
|---|---:|---:|
| 36 of 366 | 2 of 14 | **6 of 14** |
| 73 of 366 | 8 of 14 | 8 of 14 |

The advantage disappeared at the larger budget. This retrospective comparison uses a previously examined test split. A new cohort would be needed to evaluate a review policy. [Explore the anonymized scores](study.json) · [Inspect the ranking code](app.js)

## Results

All four models were evaluated on the same 366 photographs. Quadratic weighted kappa (QWK) measures agreement beyond chance and gives more weight to larger grade differences.

| Model | Accuracy | QWK | Errors of 2+ grades |
|---|---:|---:|---:|
| MaxViT-Tiny teacher | 83.61% | 0.9052 | 21 |
| ConvNeXt-Nano with cross-entropy | 85.52% | 0.9136 | 14 |
| ConvNeXt-Nano with standard distillation | **87.43%** | **0.9240** | 14 |
| ConvNeXt-Nano with ordinal distillation **(browser)** | 85.52% | 0.9175 | 14 |

**What changed when we added the ordinal penalty?** The two distilled students disagreed on nine scans. The ordinal student chose grade 2 in all nine, correcting one moderate case while losing four correct mild and four correct severe predictions. The large-error count stayed at 14.

![Comparison of the trained models and the interactive confusion matrix](docs/results.png)

### Compression benchmark

The ordinal student used **50.8% fewer parameters** (14.96 million versus 30.41 million). Its median CPU forward pass was **3.60× faster** (74.35 ms versus 267.96 ms). The [benchmark](research/src/benchmark.py) used PyTorch FP32, batch size one, one CPU thread, five warm-ups and 30 timed runs. Browser timing also includes image processing and attribution.

## How it works

- **Training.** A frozen MaxViT-Tiny supplies soft targets to ConvNeXt-Nano. The [ordinal objective](research/src/losses.py) combines cross-entropy, temperature-scaled KL divergence and squared differences between cumulative grade scores. The [research guide](research/README.md) documents the interrupted teacher schedule and reproduction steps.
- **Browser inference.** A [web worker](worker.ts) decodes JPEG or PNG, resizes to 224 × 224, enhances local contrast on the lightness channel and normalizes the input. ONNX Runtime Web runs the exported model. Selected photographs stay in browser memory.
- **Explanation.** The [Grad-CAM implementation](core.ts) uses the final 640 × 7 × 7 feature tensor to highlight regions contributing to the selected grade. The overlay cannot establish lesion location.

## Verification

After the build, run the following checks.

~~~sh
npm run typecheck
npm test
npx playwright install chromium
npm run test:browser
~~~

The [parity tests](tests/parity.test.cjs) compare preprocessing, logits, grades and overlays with Python fixtures. The [browser test](tests/bench.spec.cjs) exercises inference, cache reuse, error handling, multi-image review and responsive layouts. The [workflow](.github/workflows/verify.yml) runs these checks on pushes and pull requests.

## Deploy on Vercel

Import this repository with the **Other** framework preset and the repository root as the project directory. The [deployment configuration](vercel.json) builds with `npm run build` and serves `dist`. Local and Vercel builds include 12 [credited sample photos](credits.txt) by default. Set `SHOW_SAMPLES=false` to hide them or `SHOW_SAMPLES=true` to enable them in a local build.

## Data and scope

The [APTOS 2019 study](https://www.kaggle.com/competitions/aptos2019-blindness-detection) used 2,929 training, 367 validation and 366 test images. Identical decoded images stayed together. Patient-level separation could not be verified. Results represent one split and one seed.

The repository contains [public examples and credits](credits.txt), model parts and anonymous evaluation rows. It excludes APTOS photographs and private fixtures. Anyone with access to a hosted build can download the exported weights.
