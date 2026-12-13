import argparse
import shutil
import subprocess
import re
import csv
import io
from pathlib import Path
from zipfile import ZipFile

COMPETITION = "aptos2019-blindness-detection"


def acquire(data, archive):
    data.mkdir(parents=True, exist_ok=True)
    if archive is None:
        archive = data / (COMPETITION + ".zip")
        if not archive.exists():
            subprocess.run(["kaggle", "competitions", "download", "-c", COMPETITION, "-p", str(data)], check=True)
    with ZipFile(archive) as z:
        if {"train_1.csv", "valid.csv", "test.csv"}.issubset(z.namelist()):
            rows = []
            for csv_name, folder in [("train_1.csv", "train_images"), ("valid.csv", "val_images"), ("test.csv", "test_images")]:
                for row in csv.DictReader(io.StringIO(z.read(csv_name).decode("utf-8-sig"))):
                    name = row["id_code"]
                    if not re.fullmatch("[0-9a-f]{12}", name) or row["diagnosis"] not in {"0", "1", "2", "3", "4"}:
                        raise ValueError("Unexpected APTOS label record.")
                    rows.append((name, int(row["diagnosis"]), f"{folder}/{folder}/{name}.png"))
            if len(rows) != 3662 or len({r[0] for r in rows}) != 3662:
                raise ValueError("Unexpected labeled image count.")
            target = data / "train_images"
            target.mkdir(exist_ok=True)
            for name, grade, member in rows:
                dest = target / (name + ".png")
                temp = dest.with_suffix(".part")
                with z.open(member) as src, temp.open("wb") as out:
                    shutil.copyfileobj(src, out)
                temp.replace(dest)
            with (data / "train.csv").open("w", newline="") as labels:
                writer = csv.writer(labels)
                writer.writerow(["id_code", "diagnosis"])
                writer.writerows((n, g) for n, g, _ in sorted(rows))
            return
        names = [n for n in z.namelist() if re.fullmatch(r"train_images/[0-9a-f]{12}\.png", n)]
        if len(set(names)) != 3662 or len(names) != 3662 or "train.csv" not in z.namelist():
            raise ValueError("Expected the original APTOS competition ZIP.")
        for name in ["train.csv", *names]:
            dest = data / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix(".part")
            with z.open(name) as source, temp.open("wb") as target:
                shutil.copyfileobj(source, target)
            temp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    args = p.parse_args()
    acquire(args.data, args.archive)
