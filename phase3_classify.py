"""Phase 3 - Feature extraction + classification (Kidney 2 - Suhail).

One CSV row per image: features of the Phase 2 kidney mask, measured on the ORIGINAL grey image,
plus two label columns, Kidney (1/0) and Tumor (1/0), read from the ground truth (labels are
what the classifier learns; they are never used to compute the features).
15 all-zero rows with Kidney = 0, Tumor = 0 represent images without a kidney (lecturer's instruction).

Classifier: SVM with RBF kernel after StandardScaler; C and gamma tuned by 5-fold cross-validation
on the training rows, grouped by patient. Trained on the training rows, tested once on the test rows.
"""
import numpy as np
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import label, regionprops
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
LEVELS = 32
N_ZERO_ROWS = {"train": 12, "test": 3}
FEATURES = ["area", "perimeter", "perimeter_area_ratio", "circularity", "compactness", "eccentricity",
            "solidity", "extent", "equivalent_diameter", "n_regions",
            "glcm_energy", "glcm_contrast", "glcm_homogeneity", "glcm_correlation", "glcm_entropy",
            "grey_mean", "grey_variance", "grey_skewness", "grey_kurtosis"]
PARAM_GRID = {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1, 1]}


def shape_features(mask):
    """Shape of the whole kidney mask (both kidneys together)."""
    r = regionprops(mask.astype(np.uint8))[0]
    p = r.perimeter + 1e-8
    return [r.area, r.perimeter, p / r.area, 4 * np.pi * r.area / p ** 2, p ** 2 / (4 * np.pi * r.area),
            r.eccentricity, r.solidity, r.extent, r.equivalent_diameter_area, label(mask).max()]


def glcm_features(img, mask):
    """GLCM energy, contrast, homogeneity, correlation, entropy (4 angles averaged). Pixels outside
    the mask get level 0 and that row/column is dropped, so only texture inside the kidney counts."""
    ys, xs = np.where(mask)
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.int32)
    inside = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    q = np.where(inside, 1 + crop * (LEVELS - 1) // 256, 0).astype(np.uint8)
    glcm = graycomatrix(q, [1], ANGLES, levels=LEVELS, symmetric=True)[1:, 1:].astype(np.float64)
    glcm /= glcm.sum(axis=(0, 1), keepdims=True) + 1e-12
    props = [float(graycoprops(glcm, p).mean()) for p in ("energy", "contrast", "homogeneity", "correlation")]
    entropy = float(-np.mean(np.sum(glcm * np.log2(glcm + 1e-12), axis=(0, 1))))
    return props + [entropy]


def grey_features(img, mask):
    """First-order statistics of the grey levels inside the mask (no HU)."""
    v = img[mask].astype(np.float64)
    return [v.mean(), v.var(), float(skew(v)), float(kurtosis(v))]


def extract(img, mask):
    """Feature vector of one image. An empty mask gives all zeros (no kidney found)."""
    if mask.sum() < 2:
        return [0.0] * len(FEATURES)
    return [float(x) for x in shape_features(mask) + glcm_features(img, mask) + grey_features(img, mask)]


def zero_rows():
    """All-zero records for images without a kidney: Kidney = 0, Tumor = 0."""
    rows = []
    for split, n in N_ZERO_ROWS.items():
        for i in range(n):
            rows.append({"image_id": f"no_kidney_{split}_{i + 1:02d}", "case": -1 - len(rows), "split": split,
                         **{f: 0.0 for f in FEATURES}, "Kidney": 0, "Tumor": 0})
    return rows


def train_and_test(table, target):
    """SVM on the training rows, tuned by grouped 5-fold CV, evaluated once on the test rows."""
    train, test = table[table["split"] == "train"], table[table["split"] == "test"]
    X, y, groups = train[FEATURES].values, train[target].values, train["case"].values
    folds = GroupKFold(n_splits=5)
    search = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced")),
                          PARAM_GRID, cv=folds, scoring="accuracy")
    search.fit(X, y, groups=groups)
    pred = search.best_estimator_.predict(test[FEATURES].values)
    tn, fp, fn, tp = confusion_matrix(test[target].values, pred, labels=[0, 1]).ravel()
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return search.best_estimator_, pred, {
        "target": target,
        "accuracy": float((tp + tn) / len(pred)), "recall": float(recall),
        "specificity": float(tn / max(tn + fp, 1)), "precision": float(precision),
        "f1": float(2 * precision * recall / max(precision + recall, 1e-8)),
        "cv_accuracy": float(search.best_score_),
        "best_params": {k.replace("svc__", ""): v for k, v in search.best_params_.items()},
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "n_train": int(len(train)), "n_test": int(len(test)),
    }
