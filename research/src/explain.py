import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from .dataset import NORMALIZE, enhance


def explain(model, image):
    rgb = enhance(image)
    device = next(model.parameters()).device
    captured = []
    hook = model.stages[-1].register_forward_hook(lambda module, args, output: captured.append(output))
    try:
        with torch.enable_grad():
            x = NORMALIZE(rgb).unsqueeze(0).to(device).requires_grad_(True)
            logits = model(x)
            grade = logits.argmax(1).item()
            activation = captured[0]
            grad, = torch.autograd.grad(logits[0, grade], activation)
            cam = (grad.mean((2, 3), keepdim=True) * activation).sum(1, keepdim=True).relu()
            cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
            cam = (cam / cam.max().clamp_min(1e-10)).detach().cpu().numpy()
    finally:
        hook.remove()
    alpha = .65 * cam[:, :, None]
    overlay = (1 - alpha) * np.asarray(rgb) + alpha * np.array([255, 85, 0])
    return grade, logits.detach().softmax(1)[0].cpu().tolist(), rgb, Image.fromarray(overlay.astype("uint8"))
