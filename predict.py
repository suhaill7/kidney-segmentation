"""Kidney 2 (Suhail): run the final pipeline on ONE image. No GUI - the group prototype calls this.

    from predict import process_image
    r = process_image("dataset/test/images/case_00003_z086.png")
    r["mask"]        black/white segmentation mask (uint8, 0 or 255)
    r["overlay"]     RGB: original image + thin red boundary (ours) + green boundary (ground truth)
    r["enhanced"]    the Phase 1 output the segmentation ran on
    r["dice"], r["iou"]   if the ground-truth mask is found next to the image
    r["prediction"]  Phase 3 SVM output, e.g. {"Kidney": 1, "Tumor": 0}

Needs outputs/settings.json and outputs/phase3_svm_models.joblib (written by run_all.py).
"""
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import phase1_enhance as p1
import phase2_segment as p2
import phase3_classify as p3

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def load_settings():
    return json.loads((OUT / "settings.json").read_text())


def gt_mask_for(image_path):
    """Ground-truth mask next to the image (dataset/<split>/masks/<same name>), if it exists."""
    p = Path(image_path).parent.parent / "masks" / Path(image_path).name
    return np.array(Image.open(p).convert("L")) > 127 if p.exists() else None


def overlay_rgb(original, pred, gt=None, alpha=0.75):
    """Original image with thin semi-transparent boundaries: red = segmentation, green = ground truth."""
    rgb = np.stack([original] * 3, axis=-1).astype(np.float64)
    for mask, colour in ((gt, (0, 255, 0)), (pred, (255, 0, 0))):
        if mask is None or not mask.any():
            continue
        edge = mask & ~ndi.binary_erosion(mask)          # 1-pixel boundary
        rgb[edge] = (1 - alpha) * rgb[edge] + alpha * np.array(colour)
    return rgb.astype(np.uint8)


def process_image(image_path, settings=None, models=None):
    """Phase 1 (best algorithm) -> Phase 2 (final segmentation) -> Phase 3 (Kidney / Tumor prediction)."""
    settings = settings or load_settings()
    original = np.array(Image.open(image_path).convert("L"))
    enhanced = p1.enhance(original, settings["enhancement"])
    mask = p2.segment(enhanced, settings["segmentation"], **settings["params"])[0]
    gt = gt_mask_for(image_path)
    result = {"original": original, "enhanced": enhanced, "mask": (mask * 255).astype(np.uint8),
              "overlay": overlay_rgb(original, mask, gt), "gt": gt}
    if gt is not None:
        result["dice"], result["iou"] = p2.dice(mask, gt), p2.iou(mask, gt)
    models = models if models is not None else (joblib.load(OUT / "phase3_svm_models.joblib")
                                                if (OUT / "phase3_svm_models.joblib").exists() else {})
    features = np.array(p3.extract(original, mask))[None]
    result["prediction"] = {t: int(m.predict(features)[0]) for t, m in models.items()}
    return result
