"""Prototype for Kidney 2 (Suhail). The group app can call process_image() directly:

    from kidney2_app import process_image
    result = process_image("dataset/test/images/case_00003_z086.png")
    result["mask"]      -> black/white segmentation mask (uint8, 0 or 255)
    result["overlay"]   -> RGB image: original + thin red boundary (ours) + green boundary (ground truth)

Standalone:  python kidney2_app.py   (pick one of the 10 test images from the list)
Needs outputs/settings.json and outputs/phase3_svm_models.joblib from run_all.py.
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
TEST_IMAGES = ROOT / "dataset" / "test" / "images"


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


def run_app():
    """Standalone window (tkinter is imported here, so process_image() works without it)."""
    import tkinter as tk
    from tkinter import ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    class App(tk.Tk):
        def __init__(self):
            super().__init__()
            self.title("Kidney 2 (Suhail) - KiTS23 kidney segmentation")
            self.geometry("1350x800")
            self.settings = load_settings()
            self.models = joblib.load(OUT / "phase3_svm_models.joblib")
            left = ttk.Frame(self, padding=6)
            left.pack(side="left", fill="y")
            ttk.Label(left, text="Test images").pack()
            self.files = sorted(TEST_IMAGES.glob("*.png"))
            self.listbox = tk.Listbox(left, width=24, height=20)
            for f in self.files:
                self.listbox.insert("end", f.stem)
            self.listbox.pack(fill="y")
            self.listbox.bind("<<ListboxSelect>>", lambda e: self.show())
            self.info = tk.Text(left, width=30, height=14, font=("Courier", 11))
            self.info.pack(pady=8)
            self.fig = Figure(figsize=(11, 7.5))
            self.canvas = FigureCanvasTkAgg(self.fig, self)
            self.canvas.get_tk_widget().pack(side="right", fill="both", expand=True)

        def show(self):
            sel = self.listbox.curselection()
            if not sel:
                return
            r = process_image(self.files[sel[0]], self.settings, self.models)
            self.fig.clear()
            best = p1.ALGORITHMS[self.settings["enhancement"]][1]
            for k, (title, img) in enumerate([("Original", r["original"]), (f"Enhanced: {best}", r["enhanced"]),
                                              ("Segmentation mask", r["mask"]), ("Overlay (red = ours, green = truth)", r["overlay"])]):
                ax = self.fig.add_subplot(2, 2, k + 1)
                ax.imshow(img, cmap=None if img.ndim == 3 else "gray")
                ax.set_title(title)
                ax.axis("off")
            self.fig.tight_layout()
            self.canvas.draw()
            text = f"{self.files[sel[0]].stem}\n\n"
            if "dice" in r:
                text += f"Dice {r['dice']:.3f}\nIoU  {r['iou']:.3f}\n\n"
            for t, v in r["prediction"].items():
                text += f"{t}: {'yes' if v else 'no'}\n"
            self.info.delete("1.0", "end")
            self.info.insert("end", text)


    App().mainloop()


if __name__ == "__main__":
    run_app()
