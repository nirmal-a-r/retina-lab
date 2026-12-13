import json
import argparse
import platform
import time
from importlib.metadata import version
from pathlib import Path
import numpy as np
import torch
from .models import model_for, load_model, TEACHER, STUDENT


@torch.inference_mode()
def measure(model, x):
    model.eval()
    for _ in range(5):
        model(x)
    times = []
    for _ in range(30):
        start = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - start) * 1000)
    return dict(parameters=sum(p.numel() for p in model.parameters()),
                state_mib=sum(t.numel() * t.element_size() for t in model.state_dict().values()) / 2**20,
                median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)))


def run(trained=False):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    x = torch.randn(1, 3, 224, 224)
    if trained:
        from .dataset import Fundus
        x = Fundus(Path("data"), "val")[0][0].unsqueeze(0)
    report = dict(cpu=platform.processor(), torch=str(torch.__version__), timm=version("timm"),
                  threads=1, batch=1, warmup=5, repetitions=30, scope="Random-weight CPU FP32 forward only")
    for mode, architecture in [("teacher", TEACHER), ("ordinal", STUDENT)]:
        model = load_model(Path("runs") / (mode + ".pt"), mode)[0] if trained else model_for(mode)
        report[mode] = dict(architecture=architecture, **measure(model, x))
    if trained:
        report["scope"] = "Trained checkpoints, CPU FP32 forward only on the first validation scan"
    report["median_speedup"] = report["teacher"]["median_ms"] / report["ordinal"]["median_ms"]
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    filename = "trained_cpu_benchmark.json" if trained else "cpu_benchmark.json"
    (out / filename).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained", action="store_true")
    run(parser.parse_args().trained)
