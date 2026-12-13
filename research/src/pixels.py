import cv2
import numpy as np
from PIL import Image

LABELS = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]

def enhance(image):
    rgb = np.asarray(image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


def normalize(rgb):
    values = (np.asarray(rgb) / 255. - [.485, .456, .406]) / [.229, .224, .225]
    return values.transpose(2, 0, 1)[None].astype("float32")
