# Kidney 2 (Suhail) — KiTS23 kidney segmentation, CT036-3-3 IPPR

Classical pipeline, no deep learning, **no HU values anywhere**, ground truth used only to validate.
**Python 3.12** (macOS). Install: `pip install -r requirements.txt`.

```
50 grey-scale PNG slices (0-255, each scaled from its own grey values)
  Phase 1  6 algorithms, each on the ORIGINAL image -> mean PSNR + CNR over the 40 training images -> best chosen
  Phase 2  on the best enhanced image only: LoG edges (edge based) | split-and-merge (region based)
           + morphology with custom structuring elements + fixed anatomical rule -> Dice + IoU
  Phase 3  group's shared columns: one row per image, 30 features + has_kidney / has_tumor; 50 kidney images + 15 real no-kidney images -> SVM
           + the lab's 9 classical classifiers compared on the same split
```

## How to run (in this order)

```bash
cd kidney-segmentation
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # 1. quick tests (7 should pass)
python get_my_images.py      # 2. ONLY if dataset/ is missing: downloads the 50 images (not needed, they are in the repo)
python run_all.py            # 3. Phases 1, 2 and 3 together; writes everything to outputs/ (a few minutes)
python -c "from predict import process_image; r = process_image('dataset/test/images/case_00003_z086.png'); print(r['dice'], r['prediction'])"
                             # 4. one image through the final pipeline (uses the saved settings, seconds)
python demo_good.py          # 5. video demo: good test image (case_00003_z086, Dice 0.95), opens one window
python demo_bad.py           # 6. video demo: bad test image (case_00004_z027, Dice 0.43), opens one window
python demo_no_kidney.py     # 7. video demo: no-kidney test slice (case_00035_z076), SVM says no kidney
```

Which file does which phase: `run_all.py` runs all three in order and calls
`phase1_enhance.py` (Phase 1), `phase2_segment.py` (Phase 2) and `phase3_classify.py` (Phase 3).

## Files (one line each)

| File | What it does |
|---|---|
| `get_my_images.py` | Downloads my 13 KiTS23 cases and saves my 50 slices as grey PNGs + ground-truth masks in `dataset/` |
| `get_no_kidney_images.py` | Downloads the 15 no-kidney slices (Phase 3 only) into `dataset/no_kidney/`, checking each case |
| `phase1_enhance.py` | Phase 1: the 6 enhancement algorithms, PSNR, CNR, and the rule that picks the best one |
| `phase2_segment.py` | Phase 2: body / bone / spine, kidney zone, LoG and split-and-merge, morphology, rule filter, Dice, IoU |
| `phase3_classify.py` | Phase 3: `make_row()` (the shared-column feature row), SVM training and testing, the lab's 9-classifier comparison |
| `run_all.py` | Runs Phases 1-3 on all 50 images and writes all tables and figures to `outputs/` |
| `predict.py` | Runs the final pipeline on one image: mask, overlay, Dice/IoU (if ground truth exists), prediction |
| `demo_good.py`, `demo_bad.py`, `demo_no_kidney.py` | Video demo: one test image each, shows original -> bilateral -> mask -> overlay (+ Dice) + SVM |
| `test_kidney.py` | Quick tests on synthetic images |
| `suhail_kidney_images.csv` | My 50 images: case, slice, train/test, kidney and tumour labels |
| `requirements.txt` | Python packages |

## Images: training and test

| | Cases | Images |
|---|---|---|
| All | 0, 1, 2, 3, 4, 6, 7, 9, 10, 11, 13, 14, 15 | 50 |
| Training | 0, 1, 2, 10, 11, 13, 14, 15 | 40 (5 per patient) — `dataset/train/` |
| Test | 3, 4, 6, 7, 9 | 10 (2 per patient) — `dataset/test/` |

No-kidney images (Phase 3 only, `dataset/no_kidney/`, list in `suhail_no_kidney_images.csv`):

| | Cases | Images |
|---|---|---|
| Training | 27, 34, 44, 52 | 12 (3 per patient) |
| Test | 35 | 3 |

Per case: 2 slices above the kidneys (20 and 35 mm past the top: liver / spleen where a kidney would be)
and 1 below (40 mm past the bottom: bowel / pelvis), worked out from that case's own labels so none
contains kidney, tumour or cyst. No group member uses these cases, and none is one of my kidney cases.
Cases 32, 43, 48 were rejected (scanner field-of-view circle changes the grey levels), 33 and 49
(above-kidney slices mostly lung), 51 (scan too short); see `dataset/no_kidney/skipped.csv`.
They are not used for the Phase 1 choice or for Phase 2 tuning / Dice.

Exact slices: `suhail_kidney_images.csv`. Selection rule: a slice qualifies if both kidneys are visible
(one each side of the image centre), each at least 40% of its largest cross-section in that patient,
and tumour + cyst cover at most 20% of the kidney; the first 13 cases (by number) with at least 10
qualifying slices were taken; 5 test cases drawn with seed 0; slices spread evenly through the
qualifying range. Slice numbers use nibabel `as_closest_canonical`, front of the body at the top
(same loader as Maneet). Ground-truth kidney mask = KiTS labels 1 + 2 + 3; tumour mask = labels 2 + 3.

## Algorithms

| Phase | Category | Algorithm | Key settings |
|---|---|---|---|
| 1 | Spatial | **Bilateral filter (winner)** | d 7, sigmaColor 40, sigmaSpace 5 |
| 1 | Spatial | Gaussian smoothing | sigma 1.5 |
| 1 | Histogram | Histogram equalisation | — |
| 1 | Histogram | CLAHE | clip 2.0, 8x8 tiles |
| 1 | Frequency (low-pass) | Butterworth low-pass | D0 40, order 3 |
| 1 | Frequency (high-pass) | Gaussian high-pass, high-frequency emphasis | D0 30, k1 1.0, k2 0.5 |
| 1 | Selection | Mean PSNR + mean CNR over the 40 training images | lowest PSNR-rank + CNR-rank; tie -> higher CNR |
| 2 | Edge based | **Laplacian of Gaussian — CHOSEN** (higher training Dice: 0.823 vs 0.761) | sigma 5, edge strength 0.02, gap closing r 4, above 70th percentile of the kidney zone, no opening, closing disk r 3 |
| 2 | Region based | Region splitting and merging (compared) | split std 10, merge diff 10, min block 8, above 70th percentile, opening r 1, closing r 3 |
| 2 | Morphology | diamond opening, disk closing, small-hole fill, cross SE for bone clean-up | |
| 2 | Bone / spine | brightest grey levels of the body (99th percentile), vertebra filled | no HU |
| 2 | Kidney selection | fixed anatomical window relative to the spine, set by hand (no ground truth) | |
| 3 | Classifier | **SVM, RBF kernel**, StandardScaler; C, gamma by 5-fold CV grouped by patient | labels: has_kidney, has_tumor |
| 3 | Comparison | The lab's 9 classifiers (Dummy, Logistic Regression, KNN, SVM, Decision Tree, Random Forest, Extra Trees, Gaussian NB, HistGradientBoosting), lab settings | same 52 train / 13 test rows |

## Results (also in `outputs/phase2_dice_iou.csv` and `outputs/phase3_metrics.csv`)

Phase 2 (Dice / IoU):

| Images | LoG (chosen) | Split-and-merge |
|---|---|---|
| Training (40) | **0.823** / 0.720 | 0.761 / 0.632 |
| Test (10) | 0.720 / 0.593 | 0.561 / 0.446 |

Phase 3 (SVM, test rows = 10 kidney images + 3 no-kidney images):

| Label | Accuracy | Recall | Specificity | Precision | F1 | CV accuracy |
|---|---|---|---|---|---|---|
| has_kidney | 0.923 | 1.000 | 0.667 | 0.909 | 0.952 | 0.945 |
| has_tumor | 0.615 | 0.000 | 1.000 | 0.000 | 0.000 | 0.782 |

has_kidney: the segmentation outlines something on every no-kidney slice (liver, spleen, muscle, bone;
`outputs/phase3_no_kidney_segmentation.png`), so the classifier must tell those blobs from kidneys.
1 of the 3 no-kidney test slices (case_00035_z073) is called "kidney".

Classifier comparison (all 9 in `outputs/phase3_classifier_comparison.csv`): for has_kidney the SVM has the
highest CV accuracy on the training rows (0.927 with lab settings; 0.945 tuned). Decision Tree and Gaussian
Naive Bayes score 100% on the 13 test rows but lower in CV (0.716, 0.869), so that is likely luck on 3
no-kidney test rows. The tuned SVM stays the main model.

## Outputs (`outputs/`)

| File | What it is |
|---|---|
| `phase1_psnr_cnr.csv` | Mean PSNR and CNR of the 6 algorithms over the 40 training images, ranks, and which won |
| `phase1_all_algorithms.png` | One image through all 6 algorithms |
| `phase1_histograms.png` | Histogram + cumulative histogram: original vs HE vs CLAHE |
| `phase1_frequency.png` | Filter profiles, H(u,v), log spectrum before / after each frequency filter |
| `phase2_tuning.csv` | Every setting tried on the training images and its Dice |
| `phase2_per_image.csv` | Dice and IoU of both algorithms for all 50 images |
| `phase2_dice_iou.csv` | Mean Dice and IoU for train and test |
| `phase2_test_overlays_log.png`, `..._split_merge.png` | 10 test images, thin boundaries: red = ours, green = truth |
| `phase2_worst_10.png`, `phase2_candidates.png` | Lowest-Dice images and every candidate considered (critical analysis) |
| `phase2_steps.png`, `phase2_structuring_elements.png` | How each algorithm builds its mask; the SEs used |
| `masks/`, `overlays/` | Black/white mask and overlay for every image |
| `phase3_features.csv` | Group's shared columns: member, organ, case, slice, has_kidney, has_tumor, 6 shape, 20 GLCM, 4 statistics (+ split, image_id); 50 kidney image rows + 15 no-kidney image rows |
| `phase3_metrics.csv` | Classifier results per label: accuracy, recall, specificity, precision, F1, CV accuracy, TN/FP/FN/TP |
| `phase3_feature_importance.csv` | Permutation importance of all 30 features for both SVMs (training and test rows) |
| `phase3_classifier_comparison.csv` / `.png` | Lab comparison: CV accuracy (training) and test accuracy, precision, recall, specificity, F1, ROC-AUC, TN/FP/FN/TP |
| `phase3_feature_importance.png` | Top 15 features for each SVM (has_kidney, has_tumor) |
| `phase3_no_kidney_segmentation.png`, `no_kidney/` | What the final segmentation outlines on the 15 no-kidney slices (+ their masks) |
| `phase3_confusion_has_kidney.png`, `..._has_tumor.png`, `metrics.json` | Confusion matrices; every number in one file |
| `settings.json`, `phase3_svm_models.joblib` | Final settings and classifiers, loaded by `predict.py` |

## For the group prototype (no GUI in this repo)

```python
from predict import process_image
r = process_image("dataset/test/images/case_00003_z086.png")
r["mask"]        # black/white mask (uint8, 0 or 255)
r["overlay"]     # original + thin red boundary (ours) + green boundary (ground truth)
r["dice"], r["iou"], r["prediction"]
```
