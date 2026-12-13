import timm
import torch
from pathlib import Path

TEACHER = "maxvit_tiny_tf_224.in1k"
STUDENT = "convnext_nano.d1h_in1k"


def model_for(mode, pretrained=False):
    architecture = TEACHER if mode == "teacher" else STUDENT
    local = Path("weights") / (architecture + ".safetensors")
    cfg = {"file": str(local), "source": "file"} if pretrained and local.is_file() else None
    return timm.create_model(architecture, pretrained=pretrained, num_classes=5, pretrained_cfg_overlay=cfg)


def load_model(path, mode, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["mode"] != mode or ckpt["architecture"] != (TEACHER if mode == "teacher" else STUDENT):
        raise ValueError("Checkpoint architecture or training objective mismatch.")
    model = model_for(mode)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
