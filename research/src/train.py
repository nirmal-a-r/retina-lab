import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score
from torch.utils.data import DataLoader
from .dataset import Fundus
from .models import model_for, load_model, TEACHER, STUDENT
from .losses import objective


def train(args):
    torch.set_num_threads(2)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest_hash = hashlib.sha256((args.data / "manifest.csv").read_bytes()).hexdigest()
    teacher = None
    if args.mode in ("kd", "ordinal"):
        teacher, parent = load_model(args.out / "teacher.pt", "teacher", device)
        if parent["manifest_sha256"] != manifest_hash:
            raise RuntimeError("Teacher was trained on a different split.")
        teacher.requires_grad_(False)
    # Reset initialization and augmentation streams identically for all student arms.
    torch.manual_seed(args.seed)
    model = model_for(args.mode, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    epochs = args.epochs or (20 if args.mode == "teacher" else 15)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    train_set = Fundus(args.data, "train")
    loader = DataLoader(train_set, args.batch, shuffle=True, num_workers=args.workers,
                        generator=torch.Generator().manual_seed(args.seed))
    val = DataLoader(Fundus(args.data, "val"), args.batch, num_workers=args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / (args.mode + ".pt")
    if path.exists():
        raise FileExistsError(f"Choose a fresh run directory or move {path} before retraining.")
    history = []
    best = -float("inf")
    accumulation = 128 // args.batch
    stop = getattr(args, "stop_after", None)
    if stop is not None and not 1 <= stop <= epochs:
        raise ValueError("--stop-after must be between one and the scheduled epoch count.")
    for epoch in range(stop or epochs):
        model.train()
        total = 0.
        optimizer.zero_grad(set_to_none=True)
        for i, (images, grades, _) in enumerate(loader):
            images, grades = images.to(device), grades.to(device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda" and torch.cuda.is_bf16_supported()):
                with torch.no_grad():
                    targets = teacher(images) if teacher is not None else None
                logits = model(images)
            loss = objective(args.mode, logits, grades, targets)
            group_start = (i // accumulation) * accumulation * args.batch
            group_size = min(128, len(train_set) - group_start)
            (loss * len(grades) / group_size).backward()
            if (i + 1) % accumulation == 0 or i + 1 == len(loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            total += loss.item() * len(grades)
        model.eval()
        true, pred = [], []
        with torch.inference_mode():
            for images, grades, _ in val:
                pred.extend(model(images.to(device)).argmax(1).cpu().tolist())
                true.extend(grades.tolist())
        qwk = cohen_kappa_score(true, pred, weights="quadratic", labels=list(range(5)))
        row = dict(epoch=epoch + 1, train_loss=total / len(train_set), val_qwk=float(qwk),
                   lr=optimizer.param_groups[0]["lr"])
        history.append(row)
        print(row, flush=True)
        (args.out / (args.mode + "_history.json")).write_text(json.dumps(history, indent=2))
        if qwk > best:
            best = qwk
            checkpoint = dict(mode=args.mode, architecture=TEACHER if args.mode == "teacher" else STUDENT,
                              state_dict=model.state_dict(), manifest_sha256=manifest_hash,
                              seed=args.seed, best_epoch=epoch + 1, val_qwk=float(qwk))
            torch.save(checkpoint, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        scheduler.step()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["teacher", "ce", "kd", "ordinal"])
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--batch", type=int, default=8, choices=[2, 4, 8, 16, 32])
    p.add_argument("--epochs", type=int)
    p.add_argument("--stop-after", type=int, help="Stop early while retaining the full cosine schedule.")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    train(p.parse_args())
