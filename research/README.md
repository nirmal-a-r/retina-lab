# Reproducing the study

The browser ships a frozen student and anonymous evaluation rows in `study.json`. Run the website independently with Node. This directory contains the training implementation. Local reproduction requires an authorized copy of APTOS 2019 and the original experiment artifacts to reproduce the exact published weights.

From this directory, install a matching PyTorch and TorchVision pair for your hardware, then install the requirements. The export was tested on Python 3.10, PyTorch 2.8 CPU, TorchVision 0.23, timm 1.0.27 and ONNX 1.17. The original training used a CUDA-enabled nightly build. Run in a new environment and use an empty runs directory.

~~~sh
python -m pip install -r requirements.txt
python -m src.download --archive APTOS2019.zip
python -m src.dataset
python -m src.train teacher --batch 16 --stop-after 9
python -m src.train ce --batch 16
python -m src.train kd --batch 16
python -m src.train ordinal --batch 16
python -m src.evaluate
python -m src.benchmark --trained
~~~

Training grouped identical decoded RGB images within one split. The 3,662 scans represent 3,534 distinct pixel arrays. Thirty groups have conflicting labels. All labels were retained. There were 2,929 training, 367 validation and 366 test images. The teacher stopped after nine epochs on a 20-epoch schedule. The selected teacher came from epoch five. Each student trained for 15 epochs. Validation kappa selected epoch seven for the ordinal student.

The supplied study manuscript by Nirmal Ramamoorthy et al., *Lightweight Ordinal Knowledge Distillation for Privacy-Preserving Diabetic Retinopathy Screening on Edge Devices with Explainable AI*, sections 3.1–3.2, motivated the training recipe. Standard KD uses 0.4 CE and 0.3 KL(student || teacher) at temperature four with a factor of 16. The ordinal arm adds 0.3 times mean squared cumulative score error. This also changes the total gradient scale. The browser deployment and review-budget analysis extend the study.

## Regenerate artifacts

From the repository root, in a separate working copy, run the following. This replaces the model, classifier parameters, study summary and local golden fixtures. The local sample path must point to an authorized research image. Keep the original checkpoint, study CSVs, labels and sample private.

~~~sh
python scripts/export.py research --sample path/to/local/example.png
npm run build
npm test
~~~

The exporter verifies the manifest digest and head architecture, checks five Python logit comparisons, strips image identifiers and writes golden fixtures under the ignored private-fixtures directory. New training runs can change the checkpoint, metrics and test expectations. The committed tests check this specific release. Only public NEI examples 1 through 4 belong in the shared regression suite.

## Deployment

Build command `npm run build`, static directory `dist`. The ONNX asset name includes its SHA-256 prefix. The worker checks the complete digest in secure contexts and uses a versioned Cache API entry. Model, OpenCV and ONNX Runtime load on demand. The model has no quantization. No user image participates in the network requests.
