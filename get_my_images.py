"""Download Suhail's (Kidney 2) 50 KiTS23 images and save them as plain grey-scale PNGs.

Run:  python get_my_images.py          (needs suhail_kidney2_images.csv in the same folder)

What it does, per case in the CSV (13 cases):
  1. fetches that case's segmentation.nii.gz from the official KiTS23 GitHub repo (sparse checkout,
     so only the 13 files you need are downloaded)
  2. downloads that case's imaging.nii.gz from the KiTS23 imaging mirror on Hugging Face
  3. saves the chosen slices, then deletes the big volume

Output (dataset/):
  train/images/case_XXXXX_zNNN.png   grey-scale CT slice, 0-255 (40 files)
  train/masks/case_XXXXX_zNNN.png    ground-truth kidney mask (white = kidney incl. tumour/cyst)
  test/images/..., test/masks/...    same for the 10 test images
  tumor_masks/case_XXXXX_zNNN.png    ground-truth tumour+cyst mask (for the Tumor yes/no column)
  labels.csv                         image_id, split, kidney (1/0), tumor (1/0)
  montage.png                        all 50 images with the kidney outline, to check by eye

No HU window is used: each slice is scaled to 0-255 from its OWN grey values (0.5th to 99.5th
percentile, so a few extreme pixels such as metal or the scanner's padding value don't squash the
rest of the image).
"""
import csv
import subprocess
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
SELECTION = ROOT / "suhail_kidney2_images.csv"
OUT = ROOT / "dataset"
TMP = ROOT / "_kits23_tmp"
IMG_URL = "https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging/resolve/main/images/case_{:05d}.nii.gz"
LABEL_REPO = "https://github.com/neheller/kits23"


def load_upright(path):
    """NIfTI -> (H, W, Z) array, each axial slice upright (front of the body at the top).
    Same loader as the rest of the group, so slice numbers (z) mean the same thing for everyone."""
    arr = nib.as_closest_canonical(nib.load(path)).get_fdata(dtype=np.float32)
    return np.flip(arr.transpose(1, 0, 2), axis=0)


def to_grey(slice_values):
    """Scale one slice to 0-255 using its own grey values (no HU window)."""
    lo, hi = np.percentile(slice_values, [0.5, 99.5])
    return (np.clip((slice_values - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8)


def fetch_case(case):
    """Download segmentation + imaging for one case; return their paths."""
    if not TMP.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout",
                        LABEL_REPO, str(TMP)], check=True)
        subprocess.run(["git", "-C", str(TMP), "sparse-checkout", "init", "--no-cone"], check=True)
    folder = TMP / "dataset" / f"case_{case:05d}"
    seg = folder / "segmentation.nii.gz"
    if not seg.exists():
        subprocess.run(["git", "-C", str(TMP), "sparse-checkout", "add",
                        f"/dataset/case_{case:05d}/segmentation.nii.gz"], check=True)
        subprocess.run(["git", "-C", str(TMP), "checkout", "-q", "HEAD"], check=True)
    ct = folder / "imaging.nii.gz"
    if not ct.exists():
        print(f"  downloading CT for case {case} (large file, please wait) ...")
        urllib.request.urlretrieve(IMG_URL.format(case), ct)
    return ct, seg


def main():
    rows = list(csv.DictReader(open(SELECTION)))
    for split in ("train", "test"):
        (OUT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT / split / "masks").mkdir(parents=True, exist_ok=True)
    (OUT / "tumor_masks").mkdir(parents=True, exist_ok=True)

    labels, saved = [], []
    for case in sorted({int(r["case"]) for r in rows}):
        print(f"case {case}")
        ct_path, seg_path = fetch_case(case)
        ct, seg = load_upright(ct_path), load_upright(seg_path).astype(np.uint8)
        for r in (r for r in rows if int(r["case"]) == case):
            z, split, name = int(r["slice_z"]), r["split"], r["image_id"]
            kidney, tumor = seg[:, :, z] > 0, seg[:, :, z] >= 2
            Image.fromarray(to_grey(ct[:, :, z])).save(OUT / split / "images" / f"{name}.png")
            Image.fromarray((kidney * 255).astype(np.uint8)).save(OUT / split / "masks" / f"{name}.png")
            Image.fromarray((tumor * 255).astype(np.uint8)).save(OUT / "tumor_masks" / f"{name}.png")
            # labels come from the mask itself, as a check against the selection list
            labels.append({"image_id": name, "split": split, "kidney": int(kidney.any()), "tumor": int(tumor.any())})
            saved.append((OUT / split / "images" / f"{name}.png", kidney, name, split))
        ct_path.unlink()                                 # volumes are big; the PNGs are all we keep

    with open(OUT / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "split", "kidney", "tumor"])
        w.writeheader()
        w.writerows(labels)

    fig, axes = plt.subplots(5, 10, figsize=(25, 13))
    for ax, (png, kidney, name, split) in zip(axes.flat, saved):
        ax.imshow(np.array(Image.open(png)), cmap="gray")
        ax.contour(kidney, [0.5], colors="lime", linewidths=0.6)
        ax.set_title(f"{name} ({split})", fontsize=7)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "montage.png", dpi=90)
    n_train = sum(l["split"] == "train" for l in labels)
    print(f"Done: {len(labels)} images ({n_train} train, {len(labels) - n_train} test), "
          f"{sum(l['tumor'] for l in labels)} with tumour/cyst. Check dataset/montage.png")


if __name__ == "__main__":
    main()
