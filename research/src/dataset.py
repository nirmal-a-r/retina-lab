import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from .pixels import LABELS, enhance
NORMALIZE = T.Compose([T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225])])
AUGMENT = T.Compose([
    T.RandomHorizontalFlip(), T.RandomRotation(15, interpolation=T.InterpolationMode.BILINEAR),
    T.ColorJitter(brightness=.1, contrast=.1),
    T.RandomApply([T.GaussianBlur(3, (.1, 2.0))], p=.3),
])


def split_rows(frame, seed=42):
    rng = np.random.default_rng(seed)
    counts = np.bincount(frame.diagnosis, minlength=5)
    val = np.floor(counts * .1 + .5).astype(int)
    test = np.floor(counts * .2 + .5).astype(int) - val
    remaining = np.stack([counts - val - test, val, test])
    names = np.array(["train", "val", "test"])
    groups = list(frame.groupby("pixel_sha256").indices.values())
    rng.shuffle(groups)
    for indices in sorted(groups, key=len, reverse=True):
        grades = np.bincount(frame.diagnosis.iloc[indices], minlength=5)
        suitable = np.flatnonzero((remaining >= grades).all(axis=1))
        weights = remaining[suitable][:, grades > 0].sum(axis=1).astype(float)
        selected = rng.choice(suitable, p=weights / weights.sum())
        frame.loc[frame.index[indices], "split"] = names[selected]
        remaining[selected] -= grades
    assert (remaining == 0).all()
    assert frame.groupby("pixel_sha256").split.nunique().max() == 1
    return frame


def prepare(root, seed=42):
    frame = pd.read_csv(root / "train.csv", dtype={"id_code": str}).sort_values("id_code").reset_index(drop=True)
    if (frame.diagnosis.value_counts().sort_index().to_dict() != dict(enumerate([1805, 370, 999, 193, 295]))
            or not frame.id_code.is_unique or not frame.id_code.str.fullmatch("[0-9a-f]{12}").all()):
        raise ValueError("Expected the original labeled APTOS 2019 train.csv.")
    fingerprints = []
    cache = root / "enhanced224"
    cache.mkdir(exist_ok=True)
    for name in frame.id_code:
        with Image.open(root / "train_images" / (name + ".png")) as im:
            rgb = im.convert("RGB")
            digest = hashlib.sha256(str(rgb.size).encode())
            digest.update(rgb.tobytes())
            fingerprints.append(digest.hexdigest())
            enhance(rgb).save(cache / (name + ".png"))
    frame["pixel_sha256"] = fingerprints
    split_rows(frame, seed)
    assert frame.groupby("pixel_sha256").split.nunique().max() == 1
    counts = pd.crosstab(frame.split, frame.diagnosis)
    if counts.min().min() < 1:
        raise ValueError("A split is missing a grade.")
    frame.to_csv(root / "manifest.tmp", index=False, lineterminator="\r\n")
    (root / "manifest.tmp").replace(root / "manifest.csv")
    print(counts)


class Fundus(Dataset):
    def __init__(self, root, split):
        manifest = pd.read_csv(root / "manifest.csv", dtype={"id_code": str})
        self.rows = manifest[manifest.split == split].reset_index(drop=True)
        self.root = root
        self.training = split == "train"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        cached = self.root / "enhanced224" / (row.id_code + ".png")
        if cached.exists():
            with Image.open(cached) as image:
                rgb = image.convert("RGB")
        else:
            with Image.open(self.root / "train_images" / (row.id_code + ".png")) as image:
                rgb = enhance(image)
        return NORMALIZE(AUGMENT(rgb) if self.training else rgb), int(row.diagnosis), row.id_code


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    prepare(parser.parse_args().data)
