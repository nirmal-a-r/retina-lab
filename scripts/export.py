"""Run locally against the private research project. Only aggregate and anonymous outputs ship."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("project", type=Path)
parser.add_argument("--sample", type=Path, required=True)
args = parser.parse_args()
project = args.project.resolve()
sys.path.insert(0, str(project))
from src.models import load_model
from src.dataset import enhance, NORMALIZE
from src.explain import explain


def write(name, value):
    (ROOT / name).write_text(json.dumps(value, separators=(',', ':')), encoding='utf8')


class Export(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        grid = self.model.forward_features(x)
        return self.model.forward_head(grid), grid


torch.set_num_threads(2)
model, ckpt = load_model(project / 'runs/ordinal.pt', 'ordinal')
assert ckpt['manifest_sha256'] == hashlib.sha256((project/'data/manifest.csv').read_bytes()).hexdigest()
print(model.head, ckpt['best_epoch'], ckpt['val_qwk'])
assert isinstance(model.norm_pre, nn.Identity)
assert model.head.global_pool.pool_type == 'avg'
assert isinstance(model.head.fc, nn.Linear)
assert isinstance(model.head.norm, nn.LayerNorm)
write('head.json', dict(gamma=model.head.norm.weight.tolist(), W=model.head.fc.weight.tolist(),
                        eps=model.head.norm.eps))
target = ROOT / 'student.onnx'
torch.onnx.export(Export(model).eval(), torch.zeros(1,3,224,224), str(target), opset_version=17,
                  input_names=['image'], output_names=['logits','features'], dynamo=False)
session = ort.InferenceSession(str(target), providers=['CPUExecutionProvider'])
fixtures = ROOT / 'private-fixtures'
fixtures.mkdir(exist_ok=True)
inputs = [args.sample] + [ROOT / f'{i}.jpg' for i in range(4)]
for i, path in enumerate(inputs):
    photo = Image.open(path).convert('RGB')
    rgb = photo.resize((224,224), Image.Resampling.BILINEAR)
    enhanced = enhance(photo)
    x = NORMALIZE(enhanced).unsqueeze(0)
    photo.save(fixtures/f'{i}.png')
    grade, scores, _, overlay = explain(model, photo)
    with torch.no_grad():
        logits = model(x).numpy()[0]
    actual = session.run(['logits'], {'image':x.numpy()})[0][0]
    print(i, grade, max(scores), 'logit difference', np.max(abs(logits-actual)))
    assert np.max(abs(logits-actual)) < 1e-4
    for stage, image in [('resize',rgb),('enhanced',enhanced),('cam',overlay)]:
        (fixtures/f'{i}.{stage}').write_bytes(image.tobytes())
    write(f'private-fixtures/{i}.json',dict(scores=scores,logits=logits.tolist(),grade=grade))

with (project/'data/manifest.csv').open() as f:
    manifest = list(csv.DictReader(f))
counts = {s:sum(r['split']==s for r in manifest) for s in ('train','val','test')}
truth = {r['id_code']:int(r['diagnosis']) for r in manifest if r['split']=='test'}
groups = {}
for r in manifest:
    assert groups.setdefault(r['pixel_sha256'],r['split']) == r['split']
order = sorted(truth)
out = project/'outputs'
def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))
models = {}
for metrics in read_csv(out/'results.csv'):
    mode = metrics['mode']
    rows = {r['id_code']:r for r in read_csv(out/f'{mode}_predictions.csv')}
    assert rows.keys() == truth.keys()
    scores = [[float(rows[k][f'p{i}']) for i in range(5)] for k in order]
    assert all(int(rows[k]['truth'])==truth[k] and int(rows[k]['prediction'])==np.argmax(s) for k,s in zip(order,scores))
    history = json.loads((project/f'runs/{mode}_history.json').read_text())
    models[mode] = dict(scores=scores, history=history, params=int(metrics['parameters']),
                        size=float(metrics['checkpoint_mib']), qwk=float(metrics['qwk']))
benchmark = json.loads((out/'trained_cpu_benchmark.json').read_text())
write('study.json',dict(counts=counts,truth=[truth[k] for k in order],models=models,
                        times={k:benchmark[k]['median_ms'] for k in ('teacher','ordinal')},
                        epoch=ckpt['best_epoch'],validation=ckpt['val_qwk']))
