"""Phase 3 - Feature extraction + classification (Kidney 2 - Suhail).

Uses the GROUP'S SHARED PHASE 3 COLUMNS. make_row() is the one shared function that makes every
row, so every member's CSV has the same columns, measured the same way:

  ID       member, organ, case, slice
  LABELS   has_kidney, has_tumor                                   (1 = yes, 0 = no)
  SHAPE    area, perimeter_area_ratio, compactness, circularity, eccentricity, solidity   (pixels)
  GLCM     energy / contrast / homogeneity / correlation / entropy  x  0, 45, 90, 135 degrees
  STATS    mean, variance, skewness, kurtosis                       (grey levels, no HU)

Rules followed:
  - features come from our own PREDICTED mask (Phase 2), measured on the original grey image (0-255)
  - two kidneys on a slice: every feature is computed per kidney and the two are averaged
  - no mask found: every feature is 0
  - GLCM: grey 0-255 -> 32 levels (grey // 8), distance 1, only pixel pairs with BOTH pixels inside the mask
  - columns are read by name; extra columns (split, image_id) are only ADDED at the end

Classifier: SVM (RBF kernel) after StandardScaler, C and gamma tuned by 5-fold cross-validation on
the training rows grouped by patient; trained once, tested once on the test rows.
"""
import numpy as np
from scipy.stats import kurtosis, skew
from skimage.feature import graycoprops
from skimage.measure import label, regionprops
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MEMBER, ORGAN = "Suhail", "kidney"
LEVELS = 32                                   # GLCM grey levels (shared rule)
DISTANCE = 1                                  # GLCM pixel distance (shared rule)
# offsets (row step, column step) for each GLCM angle, same convention as scikit-image
ANGLES = {0: (0, 1), 45: (-1, 1), 90: (-1, 0), 135: (-1, -1)}
GLCM_PROPS = ["energy", "contrast", "homogeneity", "correlation", "entropy"]

ID_COLUMNS = ["member", "organ", "case", "slice"]
LABEL_COLUMNS = ["has_kidney", "has_tumor"]
SHAPE_COLUMNS = ["area", "perimeter_area_ratio", "compactness", "circularity", "eccentricity", "solidity"]
GLCM_COLUMNS = [f"{p}_{a}" for p in GLCM_PROPS for a in ANGLES]
STAT_COLUMNS = ["mean", "variance", "skewness", "kurtosis"]
FEATURES = SHAPE_COLUMNS + GLCM_COLUMNS + STAT_COLUMNS          # 30 numbers, used by the classifier
EXTRA_COLUMNS = ["split", "image_id"]                            # added by us, at the end only
COLUMNS = ID_COLUMNS + LABEL_COLUMNS + FEATURES + EXTRA_COLUMNS

N_ZERO_ROWS = {"train": 12, "test": 3}       # all-zero rows = images without a kidney (lecturer)
PARAM_GRID = {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1, 1]}


# ---------------------------------------------------------------- one object (one kidney)
def shape_features(region):
    """Shape of one blob, in pixels."""
    area, perimeter = float(region.area), float(region.perimeter) + 1e-8
    return {"area": area,
            "perimeter_area_ratio": perimeter / area,
            "compactness": perimeter ** 2 / (4 * np.pi * area),     # 1 for a circle, larger = less compact
            "circularity": 4 * np.pi * area / perimeter ** 2,       # 1 for a circle, smaller = less round
            "eccentricity": float(region.eccentricity),
            "solidity": float(region.solidity)}


def glcm_one_angle(levels, mask, dy, dx):
    """Symmetric, normalised 32 x 32 GLCM for one direction, counting only pixel pairs where BOTH
    pixels are inside the mask (so the tissue around the kidney does not leak into its texture)."""
    h, w = levels.shape
    y0, y1 = max(0, -dy), h - max(0, dy)
    x0, x1 = max(0, -dx), w - max(0, dx)
    a, b = levels[y0:y1, x0:x1], levels[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    both = mask[y0:y1, x0:x1] & mask[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    m = np.zeros((LEVELS, LEVELS), np.float64)
    np.add.at(m, (a[both], b[both]), 1)
    m = m + m.T                                            # symmetric: (i, j) and (j, i) counted alike
    return m / m.sum() if m.sum() > 0 else m


def glcm_features(grey, mask):
    """5 GLCM properties at 4 angles (distance 1, 32 levels) for one blob."""
    levels = (grey.astype(np.int32) * LEVELS // 256).astype(np.int64)   # shared grey conversion: 0-255 -> 0-31
    out = {}
    for angle, (dy, dx) in ANGLES.items():
        m = glcm_one_angle(levels, mask, dy * DISTANCE, dx * DISTANCE)
        if m.sum() == 0:                                   # blob too thin for this direction
            out.update({f"{p}_{angle}": 0.0 for p in GLCM_PROPS})
            continue
        p4 = m[:, :, None, None]
        out[f"energy_{angle}"] = float(graycoprops(p4, "energy")[0, 0])
        out[f"contrast_{angle}"] = float(graycoprops(p4, "contrast")[0, 0])
        out[f"homogeneity_{angle}"] = float(graycoprops(p4, "homogeneity")[0, 0])
        out[f"correlation_{angle}"] = float(np.nan_to_num(graycoprops(p4, "correlation")[0, 0]))  # flat blob -> 0
        out[f"entropy_{angle}"] = float(-np.sum(m[m > 0] * np.log2(m[m > 0])))
    return out


def stat_features(grey, mask):
    """First-order grey-level statistics inside the blob (no HU)."""
    v = grey[mask].astype(np.float64)
    return {"mean": float(v.mean()), "variance": float(v.var()),
            "skewness": float(np.nan_to_num(skew(v))), "kurtosis": float(np.nan_to_num(kurtosis(v)))}


# ---------------------------------------------------------------- the shared row function
def feature_values(grey, predicted_mask):
    """The 30 feature values of one image. Each kidney (connected blob) is measured on its own and
    the blobs are averaged (two kidneys -> average of the two). Empty mask -> all zeros."""
    parts = label(predicted_mask)
    blobs = [r for r in regionprops(parts) if r.area >= 2]
    if not blobs:
        return {c: 0.0 for c in FEATURES}
    per_blob = []
    for r in blobs:
        blob = parts == r.label
        per_blob.append({**shape_features(r), **glcm_features(grey, blob), **stat_features(grey, blob)})
    return {c: float(np.mean([f[c] for f in per_blob])) for c in FEATURES}


def make_row(case, slice_z, grey, predicted_mask, has_kidney, has_tumor,
             member=MEMBER, organ=ORGAN, split="", image_id=""):
    """ONE shared function that makes every row (same for every member)."""
    return {"member": member, "organ": organ, "case": int(case), "slice": int(slice_z),
            "has_kidney": int(has_kidney), "has_tumor": int(has_tumor),
            **feature_values(grey, predicted_mask),
            "split": split, "image_id": image_id}


def extract(grey, predicted_mask):
    """Feature vector in FEATURES order (used by predict.py)."""
    values = feature_values(grey, predicted_mask)
    return [values[c] for c in FEATURES]


def zero_rows():
    """All-zero records for images without a kidney (has_kidney = 0, has_tumor = 0).
    They are not real slices, so case and slice are set to -1."""
    rows = []
    for split, n in N_ZERO_ROWS.items():
        for i in range(n):
            row = make_row(-1, -1, np.zeros((2, 2), np.uint8), np.zeros((2, 2), bool), 0, 0,
                           split=split, image_id=f"no_kidney_{split}_{i + 1:02d}")
            rows.append(row)
    return rows


# ---------------------------------------------------------------- classifier
def train_and_test(table, target):
    """SVM on the training rows (columns read by name), tuned by grouped 5-fold CV, tested once."""
    train, test = table[table["split"] == "train"], table[table["split"] == "test"]
    groups = np.where(train["case"] >= 0, train["case"], -1000 - np.arange(len(train)))  # each zero row on its own
    search = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced")),
                          PARAM_GRID, cv=GroupKFold(n_splits=5), scoring="accuracy")
    search.fit(train[FEATURES].values, train[target].values, groups=groups)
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


def feature_importance(model, table, target, split="train", repeats=30):
    """Permutation importance: shuffle one column at a time and measure how much accuracy drops.
    Bigger drop = the SVM relies on that feature more. Uses the given split's rows (default: training)."""
    rows = table[table["split"] == split]
    result = permutation_importance(model, rows[FEATURES].values, rows[target].values,
                                    scoring="accuracy", n_repeats=repeats, random_state=0)
    return {f: (float(m), float(s)) for f, m, s in zip(FEATURES, result.importances_mean, result.importances_std)}


SEED = 73   # same seed as the lab notebook


def lab_classifiers():
    """The 9 classifiers from the lab notebook, with the lab's settings (no tuning)."""
    return {
        "Dummy baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=2500, random_state=SEED),
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=7),
        "Support Vector Machine": SVC(kernel="rbf", random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=SEED, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=250, random_state=SEED, class_weight="balanced"),
        "Extra Trees": ExtraTreesClassifier(n_estimators=250, random_state=SEED, class_weight="balanced"),
        "Gaussian Naive Bayes": GaussianNB(),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=SEED),
    }


def compare_classifiers(table, target):
    """Train each lab classifier on the training rows, test once on the test rows.
    Features are standardised (scaler fitted on training rows only, inside the pipeline).
    cv_accuracy = 5-fold GroupKFold on training rows (same patient never in train and validation)."""
    train, test = table[table["split"] == "train"], table[table["split"] == "test"]
    groups = np.where(train["case"] >= 0, train["case"], -1000 - np.arange(len(train)))
    X_tr, y_tr, X_te, y_te = train[FEATURES].values, train[target].values, test[FEATURES].values, test[target].values
    out = []
    for name, clf in lab_classifiers().items():
        model = make_pipeline(StandardScaler(), clf)
        cv = cross_val_score(model, X_tr, y_tr, groups=groups, cv=GroupKFold(n_splits=5), scoring="accuracy")
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
        precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        if hasattr(model, "predict_proba"):           # score for class 1, used for ROC-AUC
            prob = model.predict_proba(X_te)[:, list(model.classes_).index(1)] if 1 in model.classes_ else np.zeros(len(y_te))
        else:                                          # SVM: distance from the boundary instead of a probability
            prob = model.decision_function(X_te)
        out.append({"target": target, "model": name, "cv_accuracy": float(cv.mean()),
                    "accuracy": float((tp + tn) / len(pred)), "precision": float(precision), "recall": float(recall),
                    "specificity": float(tn / max(tn + fp, 1)),
                    "f1": float(2 * precision * recall / max(precision + recall, 1e-8)),
                    "roc_auc": float(roc_auc_score(y_te, prob)) if len(set(y_te)) == 2 else float("nan"),
                    "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)})
    return out
