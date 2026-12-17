"""Download Suhail's 15 NO-KIDNEY KiTS23 images (Phase 3 only) and save them as grey-scale PNGs.

Run:  python get_no_kidney_images.py      (needs get_my_images.py in the same folder)

Goal: 5 cases (4 train, 1 test), 3 slices each = 15 images (12 train, 3 test).
Per case: 2 slices ABOVE the kidneys (20 and 35 mm past the top: liver / spleen where a kidney
would be) and 1 slice BELOW (40 mm past the bottom: bowel / pelvis). Slice numbers are worked out
from that case's own ground-truth labels, so no chosen slice can contain kidney, tumour or cyst.

Cases are tried in the order listed (27, 34, 44 and 35 were already checked by eye). None is used by any group member or for the kidney images.
A case is SKIPPED (and the next one tried) if:
  - its scan does not reach 35 mm above / 40 mm below the kidneys
  - its scan shows the scanner's round field-of-view edge (a grey circle around the body), which
    changes the grey levels so the image would look different from every other image
  - an "above" slice is mostly lung (it would be a too-easy "no kidney" example)
Both checks use the 0-255 grey image only (no HU).

Output:
  dataset/no_kidney/train/images/*.png, dataset/no_kidney/test/images/*.png
  dataset/no_kidney/labels.csv   image_id, case, slice_z, split, position, kidney (0), tumor (0)
  dataset/no_kidney/montage.png  all 15, to check by eye
  dataset/no_kidney/skipped.csv  cases that were tried and skipped, with the reason (for the report)
  suhail_no_kidney_images.csv    the final list of 15 images (same columns as labels.csv)
"""
import csv
import subprocess
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from get_my_images import IMG_URL, LABEL_REPO, ROOT, TMP, load_upright, to_grey

OUT = ROOT / "dataset" / "no_kidney"
GROUP_CASES = {  # every case used by a group member (kidney or tumour images)
    0, 1, 2, 3, 4, 6, 7, 9, 10, 11, 13, 14, 15,                                  # Suhail
    12, 16, 17, 18, 19, 20, 21, 22, 23, 36, 37, 38,                              # Abdul
    5, 8, 25, 41, 42, 50, 56, 88, 107, 135, 192, 211, 249, 274, 408, 417, 427,   # Maneet
    453, 572, 582,
    24, 26, 28, 29, 30, 47, 55, 67, 70, 73, 78, 79, 90, 92, 99, 102, 139, 160,   # Stephie
    186, 189, 236, 481, 573, 577,
}
# Checked by eye and kept: 27, 34, 44 (train), 35 (test).
# Checked and rejected: 32, 43, 48 (field-of-view circle), 33 (lung); 31, 39, 40, 46 skipped by this script.
TRAIN_CANDIDATES = [27, 34, 44, 49, 51, 52, 53, 54, 57, 58, 59, 60, 62, 63]
TEST_CANDIDATES = [35, 61, 64, 65, 66, 68, 69, 71]
NEED = {"train": 4, "test": 1}
POSITIONS = [("above_20mm", "top", 20), ("above_35mm", "top", 35), ("below_40mm", "bottom", 40)]


def fetch_seg(case):
    if not TMP.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout",
                        LABEL_REPO, str(TMP)], check=True)
        subprocess.run(["git", "-C", str(TMP), "sparse-checkout", "init", "--no-cone"], check=True)
    seg = TMP / "dataset" / f"case_{case:05d}" / "segmentation.nii.gz"
    if not seg.exists():
        subprocess.run(["git", "-C", str(TMP), "sparse-checkout", "add",
                        f"/dataset/case_{case:05d}/segmentation.nii.gz"], check=True)
        subprocess.run(["git", "-C", str(TMP), "checkout", "-q", "HEAD"], check=True)
    return seg


def fetch_ct(case):
    ct = TMP / "dataset" / f"case_{case:05d}" / "imaging.nii.gz"
    if not ct.exists():
        print(f"  downloading CT for case {case} (large file, please wait) ...")
        urllib.request.urlretrieve(IMG_URL.format(case), ct)
    return ct


def pick_slices(seg_path):
    """Slice numbers for the 3 positions, or None if the scan is too short."""
    seg_img = nib.as_closest_canonical(nib.load(seg_path))
    dz = float(seg_img.header.get_zooms()[2])
    seg = load_upright(seg_path)
    z = np.where((seg > 0).any(axis=(0, 1)))[0]
    picks = []
    for name, edge, mm in POSITIONS:
        s = int(z.max() + round(mm / dz)) if edge == "top" else int(z.min() - round(mm / dz))
        if not 0 <= s < seg.shape[2] or (seg[:, :, s] > 0).any():
            return None, seg
        picks.append((name, s))
    return picks, seg


def has_fov_circle(grey):
    """True if a ring near the image border is grey (almost) all the way round: the scanner's
    field-of-view circle. The circle's size differs between scans, so 3 ring sizes are tried.
    Tested on montages: circle scans (32, 43, 48) reach >= 0.92 on at least one ring;
    normal scans stay <= 0.80 (the widest patient, case 34)."""
    h, w = grey.shape
    t = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    for f in (0.43, 0.46, 0.48):
        r = f * min(h, w)
        y = np.clip((h / 2 + r * np.sin(t)).astype(int), 0, h - 1)
        x = np.clip((w / 2 + r * np.cos(t)).astype(int), 0, w - 1)
        if (grey[y, x] > 40).mean() > 0.9:
            return True
    return False


def lung_fraction(grey):
    """Share of the body that is very dark (lung, or gas). Tested: abdomen slices <= 0.015, lung slices >= 0.07."""
    lab, n = ndi.label(grey > 40)
    if n == 0:
        return 1.0
    body = ndi.binary_fill_holes(lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return float(((grey < 40) & body).sum() / max(body.sum(), 1))


def try_case(case, split):
    """Return (list of (name, position, z, grey image), None) or (None, reason)."""
    picks, seg = pick_slices(fetch_seg(case))
    if picks is None:
        return None, "scan too short above/below the kidneys"
    ct_path = fetch_ct(case)
    ct = load_upright(ct_path)
    out = []
    for pos, z in picks:
        grey = to_grey(ct[:, :, z])
        if has_fov_circle(grey):
            ct_path.unlink()
            return None, "field-of-view circle around the body"
        if pos.startswith("above") and lung_fraction(grey) > 0.03:
            ct_path.unlink()
            return None, f"slice z{z} ({pos}) is mostly lung"
        out.append((f"case_{case:05d}_z{z:03d}", pos, z, grey))
    ct_path.unlink()                                     # volumes are big; the PNGs are all we keep
    return out, None


def main():
    for split in ("train", "test"):
        (OUT / split / "images").mkdir(parents=True, exist_ok=True)
    labels, skipped, saved = [], [], []
    for split, candidates in (("train", TRAIN_CANDIDATES), ("test", TEST_CANDIDATES)):
        chosen = 0
        for case in candidates:
            if chosen == NEED[split]:
                break
            assert case not in GROUP_CASES, case
            print(f"case {case} ({split})")
            images, reason = try_case(case, split)
            if images is None:
                print(f"  skipped: {reason}")
                skipped.append({"case": case, "split": split, "reason": reason})
                continue
            for name, pos, z, grey in images:
                png = OUT / split / "images" / f"{name}.png"
                Image.fromarray(grey).save(png)
                labels.append({"image_id": name, "case": case, "slice_z": z, "split": split,
                               "position": pos, "kidney": 0, "tumor": 0})
                saved.append((png, name, split, pos))
            chosen += 1
        if chosen < NEED[split]:
            raise SystemExit(f"STOP: only {chosen} {split} cases passed - tell Claude")

    for path in (OUT / "labels.csv", ROOT / "suhail_no_kidney_images.csv"):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(labels[0]))
            w.writeheader()
            w.writerows(labels)
    with open(OUT / "skipped.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case", "split", "reason"])
        w.writeheader()
        w.writerows(skipped)

    fig, axes = plt.subplots(3, 5, figsize=(17, 11))
    for ax, (png, name, split, pos) in zip(axes.flat, saved):
        ax.imshow(np.array(Image.open(png)), cmap="gray")
        ax.set_title(f"{name} ({split}, {pos})", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "montage.png", dpi=90)
    n_train = sum(l["split"] == "train" for l in labels)
    print(f"Done: {len(labels)} no-kidney images ({n_train} train, {len(labels) - n_train} test) "
          f"from cases {sorted({l['case'] for l in labels})}; skipped {[s['case'] for s in skipped]}. "
          f"Check dataset/no_kidney/montage.png")


if __name__ == "__main__":
    main()
