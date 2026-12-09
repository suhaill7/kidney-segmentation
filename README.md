# Kidney 2 (Suhail) — KiTS23 kidney segmentation, CT036-3-3 IPPR

Classical pipeline, no deep learning, **no HU values anywhere**, ground truth used only to validate.

```
50 grey-scale PNG slices (0-255, each scaled from its own grey values)
  Phase 1  6 algorithms, each on the ORIGINAL image -> mean PSNR + CNR -> best one chosen (rank rule)
  Phase 2  on the best enhanced image only: LoG edges (edge based) | split-and-merge (region based)
           + morphology with custom structuring elements + fixed anatomical rule -> Dice + IoU
  Phase 3  one row per image: 19 features + Kidney (1/0) + Tumor (1/0), 15 all-zero rows -> SVM
```

## Images (group plan)

| | Cases | Images |
|---|---|---|
| All | 0, 1, 2, 3, 4, 6, 7, 9, 10, 11, 13, 14, 15 | 50 |
| Train | 0, 1, 2, 10, 11, 13, 14, 15 | 40 (5 per patient) |
| Test | 3, 4, 6, 7, 9 | 10 (2 per patient) |

Exact slices: `suhail_kidney2_images.csv`. Selection rule: a slice qualifies if both kidneys are visible
(one each side of the image centre), each at least 40% of its largest cross-section in that patient,
and tumour + cyst cover at most 20% of the kidney; the first 13 cases (by number) with at least 10
qualifying slices were taken; 5 test cases drawn with seed 0; slices spread evenly through the
qualifying range. Slice numbers use nibabel `as_closest_canonical` (same loader as the group).

## Algorithms

| Phase | Category | Algorithm | Key settings |
|---|---|---|---|
| 1 | Spatial | Bilateral filter | d 7, sigmaColor 40, sigmaSpace 5 |
| 1 | Spatial | Gaussian smoothing | sigma 1.5 |
| 1 | Histogram | Histogram equalisation | — |
| 1 | Histogram | CLAHE | clip 2.0, 8x8 tiles |
| 1 | Frequency (low-pass) | Butterworth low-pass | D0 40, order 3 |
| 1 | Frequency (high-pass) | Gaussian high-pass, high-frequency emphasis | D0 30, k1 1.0, k2 0.5 |
| 1 | Selection | Mean PSNR + mean CNR over all 50 images | lowest PSNR-rank + CNR-rank; tie -> higher CNR |
| 2 | Edge based | Laplacian of Gaussian (Marr-Hildreth zero-crossings) | tuned on the 40 training images |
| 2 | Region based | Region splitting and merging (quadtree + union-find merge) | tuned on the 40 training images |
| 2 | Morphology | diamond opening, disk closing, small-hole fill, cross SE for bone clean-up | |
| 2 | Bone / spine | brightest grey levels of the body (percentile), vertebra filled | no HU |
| 2 | Kidney selection | fixed anatomical window relative to the spine, set by hand (no ground truth) | |
| 3 | Classifier | SVM, RBF kernel, StandardScaler; C, gamma by 5-fold CV grouped by patient | |

## Setup and run (macOS)

```bash
cd kidney2
source ~/Downloads/kidney-segmentation/.venv/bin/activate      # or make a new venv
pip install numpy scipy scikit-image opencv-python scikit-learn matplotlib pandas joblib nibabel pillow openpyxl pytest
python -m pytest -q          # 6 quick tests
```

Put your downloaded `dataset/` folder (from kidney2-data) inside this folder, or run `python get_my_images.py` here.

```bash
python run_all.py            # Phases 1-3, a few minutes
python kidney2_app.py        # prototype: pick a test image -> original, enhanced, mask, overlay, Dice, prediction
```

## Outputs (`outputs/`)

| File | What it is |
|---|---|
| `phase1_psnr_cnr.csv` | Mean PSNR and CNR of the 6 algorithms over all 50 images, ranks, and which won |
| `phase1_all_algorithms.png` | One image through all 6 algorithms |
| `phase1_histograms.png` | Histogram + cumulative histogram: original vs HE vs CLAHE |
| `phase1_frequency.png` | Filter profiles, H(u,v), log spectrum before / after each frequency filter |
| `phase2_tuning.csv` | Every setting tried on the training images and its Dice |
| `phase2_per_image.csv` | Dice and IoU of both algorithms for all 50 images |
| `phase2_dice_iou.csv` | Mean Dice and IoU for train, test and all 50 |
| `phase2_test_overlays_log.png`, `..._split_merge.png` | 10 test images, thin boundaries: red = ours, green = truth |
| `phase2_worst_10.png` | 10 lowest-Dice images (critical analysis) |
| `phase2_steps.png`, `phase2_structuring_elements.png` | How each algorithm builds its mask; the SEs used |
| `masks/`, `overlays/` | Black/white mask and overlay for every image |
| `phase3_features.csv` / `.xlsx` | One row per image, 19 features, Kidney and Tumor columns, 15 all-zero rows |
| `phase3_confusion_kidney.png`, `..._tumor.png`, `metrics.json` | Classifier results |
| `settings.json`, `phase3_svm_models.joblib` | What the prototype loads |

## For the group prototype

```python
from kidney2_app import process_image
r = process_image("dataset/test/images/case_00003_z086.png")
r["mask"], r["overlay"], r["dice"], r["prediction"]
```
