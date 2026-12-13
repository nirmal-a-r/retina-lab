import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from sklearn.metrics import cohen_kappa_score, confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader
from .dataset import Fundus
from .models import load_model
from .explain import explain


def summarize(y, pred):
    diff = np.abs(y - pred)
    return dict(n=len(y), accuracy=float(np.mean(diff == 0)),
                qwk=cohen_kappa_score(y, pred, labels=list(range(5)), weights="quadratic"),
                adjacent=int(sum(diff == 1)), distant=int(sum(diff >= 2)),
                distant_rate=float(np.mean(diff >= 2)), under_by_2=int(sum(y - pred >= 2)),
                grade_4_to_0=int(sum((y == 4) & (pred == 0))),
                grade_0_to_4=int(sum((y == 0) & (pred == 4))))


def paired_ablation(out, rows, repeats=2000):
    """Resample exact-image groups jointly for both predictors on the fixed test set."""
    kd = pd.read_csv(out / "kd_predictions.csv", dtype={"id_code": str})
    full = pd.read_csv(out / "ordinal_predictions.csv", dtype={"id_code": str})
    pair = rows[["id_code", "pixel_sha256"]].merge(kd, on="id_code", validate="one_to_one")
    pair = pair.merge(full[["id_code", "prediction"]], on="id_code", suffixes=("_kd", "_ordinal"), validate="one_to_one")
    groups = list(pair.groupby("pixel_sha256").indices.values())
    rng = np.random.default_rng(42)
    truth = pair.truth.to_numpy()
    baseline = pair.prediction_kd.to_numpy()
    ordinal = pair.prediction_ordinal.to_numpy()

    def differences(idx):
        y, a, b = truth[idx], baseline[idx], ordinal[idx]
        qa = cohen_kappa_score(y, a, labels=range(5), weights="quadratic")
        qb = cohen_kappa_score(y, b, labels=range(5), weights="quadratic")
        distant = np.mean(np.abs(y-b) >= 2) - np.mean(np.abs(y-a) >= 2)
        return qb-qa, distant

    observed = differences(np.arange(len(pair)))
    samples = []
    for _ in range(repeats):
        indices = rng.integers(len(groups), size=len(groups))
        samples.append(differences(np.concatenate([groups[i] for i in indices])))
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    pd.DataFrame(dict(metric=["QWK", "distant_error_rate"], full_minus_kd=observed,
                      ci95_low=low, ci95_high=high, groups=len(groups), repeats=repeats)).to_csv(
                          out / "paired_ablation.csv", index=False)


def evaluate(data, runs, out):
    out.mkdir(parents=True, exist_ok=True)
    dataset = Fundus(data, "test")
    loader = DataLoader(dataset, batch_size=8)
    fingerprint = hashlib.sha256((data / "manifest.csv").read_bytes()).hexdigest()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    summaries, matrices = [], {}
    for mode in ["teacher", "ce", "kd", "ordinal"]:
        path = runs / (mode + ".pt")
        model, checkpoint = load_model(path, mode, device)
        if checkpoint["manifest_sha256"] != fingerprint:
            raise ValueError("Checkpoint does not match the evaluation manifest.")
        records = []
        with torch.inference_mode():
            for images, labels, names in loader:
                scores = model(images.to(device)).softmax(1).cpu().numpy()
                for name, grade, row in zip(names, labels.tolist(), scores):
                    records.append([name, grade, row.argmax(), *row])
        table = pd.DataFrame(records, columns=["id_code", "truth", "prediction", *[f"p{i}" for i in range(5)]])
        table.to_csv(out / (mode + "_predictions.csv"), index=False)
        y, pred = table.truth.to_numpy(), table.prediction.to_numpy()
        summaries.append(dict(mode=mode, **summarize(y, pred), parameters=sum(p.numel() for p in model.parameters()),
                              checkpoint_mib=path.stat().st_size / 2**20))
        matrices[mode] = confusion_matrix(y, pred, labels=range(5))
    results = pd.DataFrame(summaries)
    teacher_qwk = results.iloc[0].qwk
    results["qwk_retention_ratio"] = results.qwk / teacher_qwk if teacher_qwk > 0 else np.nan
    results.to_csv(out / "results.csv", index=False)
    if "pixel_sha256" in dataset.rows:
        paired_ablation(out, dataset.rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, mode in zip(axes, ["teacher", "ordinal"]):
        ConfusionMatrixDisplay(matrices[mode]).plot(ax=ax, colorbar=False, cmap="Blues",
                                                   values_format="d")
        ax.set_title(mode.capitalize())
    fig.savefig(out / "confusion.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(5, 2, figsize=(6, 13), constrained_layout=True)
    for grade, pair in enumerate(axes):
        # First test ID per true grade, independent of predictions.
        sample = dataset.rows[dataset.rows.diagnosis == grade].sort_values("id_code").iloc[0]
        with Image.open(data / "train_images" / (sample.id_code + ".png")) as image:
            pred, _, rgb, cam = explain(model, image)
        for ax, im, title in zip(pair, [rgb, cam], [f"True {grade} · {sample.id_code}", f"CAM for predicted {pred}"]):
            ax.imshow(im)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.savefig(out / "gradcam.png", dpi=160)
    plt.close(fig)
    print(results.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("outputs"))
    args = p.parse_args()
    evaluate(args.data, args.runs, args.out)
