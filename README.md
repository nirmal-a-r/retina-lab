# Retina Lab · Diabetic retinopathy grading in the browser

**How much grading accuracy survives model compression, and which mistakes remain?**

Retina Lab runs a five-grade retinal classifier locally in the browser. Compare a fundus photo with its attention map, then explore how four models graded the same 366 held-out APTOS images.

**50.8% fewer parameters** · **3.60× faster median CPU forward pass** · **0.9175 quadratic weighted kappa**

[Try it locally](#quick-start) · [Compare the models](#results) · [Inspect the training code](research/src/losses.py) · [Mobile preview](docs/mobile.png)

![Retina Lab showing a National Eye Institute photo, a movable attention loupe, five model scores and a filmstrip](docs/desktop.png)

> **Research demonstration only.** The ordinal student correctly identified just 6 of 20 severe cases. Scores are uncalibrated and the model has no image suitability check. Do not use it to diagnose disease.

## Quick start

Install Node.js 22 or 24. Run these commands from the repository root.

~~~sh
npm ci
npm run build
npm run preview
~~~

Open [localhost on port 4173](http://127.0.0.1:4173). No Python server, API key or GPU is needed for inference. The build reconstructs the 59.9 MB ONNX model from three parts in [model/](model/) and verifies its SHA-256 digest. The browser downloads it on demand and caches it when available.

### A two-minute tour

1. **Grading bench** — Choose [1.jpg](1.jpg) and [0.jpg](0.jpg) together. These public National Eye Institute photographs are separate from the training dataset. Select **Attention**, then **Divider** to compare the original and the highlighted image. Try **Loupe** for a closer look.
2. **Pipeline** — Follow one pixel through resizing and local contrast enhancement. Inspect the actual input values and model outputs.
3. **Results** — Select the cell for reference grade 4 and prediction 2. The ordinal student made that error on 11 of 29 grade-4 images.
4. **Errors** — Set the review budget to 36 images. Ranking by expected grade distance captured 6 of 14 large errors. Ranking by the lowest top score captured 2. At 73 reviews both captured 8. This is a retrospective comparison on the same test split.
5. **Loss lab** — Change only the teacher logits. Watch the distillation term change while the two other terms stay fixed.

## Results

All four runs used the same 366-image test split. Quadratic weighted kappa (QWK) measures agreement beyond chance and penalizes larger grade differences more heavily. A large error is a prediction at least two grades away from the reference.

| Model | Accuracy | QWK | Large errors |
|---|---:|---:|---:|
| MaxViT-Tiny teacher | 83.61% | 0.9052 | 21 |
| ConvNeXt-Nano · cross-entropy | 85.52% | 0.9136 | 14 |
| ConvNeXt-Nano · standard distillation | **87.43%** | **0.9240** | 14 |
| ConvNeXt-Nano · ordinal distillation (browser model) | 85.52% | 0.9175 | 14 |

**The ordinal penalty did not reduce large errors.** Standard knowledge distillation scored highest. The browser serves the ordinal experiment so visitors can inspect its failure cases. Its 30% severe-grade recall illustrates why an overall agreement score alone can be misleading.

![Comparison of held-out results and the interactive confusion matrix](docs/results.png)

### Compression benchmark

| Measure | MaxViT-Tiny | ConvNeXt-Nano |
|---|---:|---:|
| Parameters | 30,406,093 | 14,955,765 |
| Median CPU forward pass | 267.96 ms | 74.35 ms |

The benchmark used single-threaded PyTorch FP32, five warm-ups and 30 timed runs. Browser timing includes decoding, preprocessing and attribution, so it measures a different workload. [Benchmark script](research/src/benchmark.py)

## How it works

- **Training** — A frozen MaxViT-Tiny teacher supplies soft targets to ConvNeXt-Nano. Knowledge distillation transfers information about competing grades. The ordinal loss compares cumulative scores across ordered grades, so errors spanning more grade boundaries receive a larger penalty. [Loss implementation](research/src/losses.py)
- **Inference** — A [web worker](worker.ts) decodes JPEG or PNG, resizes to 224 × 224, applies contrast-limited adaptive histogram equalization (CLAHE) to luminance, normalizes the input and runs ONNX Runtime Web. Photos stay in browser memory.
- **Interpretation** — Grad-CAM uses gradients and the final 640 × 7 × 7 feature tensor to highlight regions contributing to the predicted grade. The overlay cannot confirm lesions. [Browser mathematics](core.ts)
- **Evaluation** — The [study data](study.json) contains reference grades and model scores without image IDs. The [research guide](research/README.md) covers training, evaluation and export.

## Verification

After building, run the following checks.

~~~sh
npm run typecheck
npm test
npx playwright install chromium
npm run test:browser
~~~

The [parity suite](tests/parity.test.cjs) compares browser computations with Python reference fixtures. The [browser tests](tests/bench.spec.cjs) exercise real model inference, error handling, batch review and responsive layouts. GitHub Actions runs these checks on pushes and pull requests.

## Data and limitations

[APTOS 2019](https://www.kaggle.com/competitions/aptos2019-blindness-detection) supplied 3,662 labelled images. Identical pixel groups stayed together across splits. Patient-level independence is unknown. Results come from one split and one seed, with no external clinical validation.

The repository excludes APTOS photographs and private fixtures. See [credits](credits.txt) for the public examples and third-party software. Confirm model redistribution rights before making the repository or a hosted build public. Visitors with access to the site can download its weights.
