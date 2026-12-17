"""Runs Phases 1-3 on Suhail's 50 images and writes every table / figure for the report to outputs/.

Run (after get_my_images.py):   python run_all.py

  Phase 1: 6 algorithms on every ORIGINAL image -> mean PSNR / CNR over the 40 TRAINING images
           -> best algorithm chosen (test images are only enhanced, never used to choose)
  Phase 2: LoG and split-and-merge on the best enhanced image; settings tuned on the 40 TRAINING
           images (by Dice); Dice + IoU reported for train and test separately; B/W masks + overlays
  Phase 3: group's shared columns, one row per image: 50 kidney images + 15 real no-kidney images
           (dataset/no_kidney) -> CSV; SVM for has_kidney / has_tumor,
           plus the lab's 9-classifier comparison on the same training / test split
"""
import json

import joblib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image

import phase1_enhance as p1
import phase2_segment as p2
import phase3_classify as p3

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"
OUT = ROOT / "outputs"
SWEEP = {
    "log": {"t": [0.02, 0.05, 0.1, 0.2], "sigma": [2, 3, 4, 5, 6, 8], "gap_r": [0, 1, 2, 3, 4],
            "min_pct": [20, 30, 40, 50, 60, 70, 80],
            "bone_pct": [98.0, 99.0, 99.5], "open_r": [0, 1, 2, 3], "close_r": [0, 2, 3, 5],
            "zone_fit": [0.0, 0.5, 0.8]},     # last: everything above is tuned exactly as before
    "split_merge": {"split_std": [4.0, 6.0, 10.0], "merge_diff": [6.0, 10.0, 15.0, 20.0],
                    "min_size": [4, 8, 16], "min_pct": [20, 30, 40, 50, 60, 70, 80],
                    "bone_pct": [98.0, 99.0, 99.5], "open_r": [0, 1, 2, 3], "close_r": [0, 2, 3, 5],
                    "zone_fit": [0.0, 0.5, 0.8]},
}
NAMES = {"log": "Laplacian of Gaussian", "split_merge": "Split-and-merge"}


# ---------------------------------------------------------------- data
def read_png(path):
    return np.array(Image.open(path).convert("L"))


def load_images():
    labels = pd.read_csv(DATA / "labels.csv")
    images = []
    for _, r in labels.iterrows():
        folder = DATA / r["split"]
        images.append({"id": r["image_id"], "case": int(r["image_id"][5:10]), "split": r["split"],
                       "original": read_png(folder / "images" / f"{r['image_id']}.png"),
                       "kidney": read_png(folder / "masks" / f"{r['image_id']}.png") > 127,
                       "tumor_gt": read_png(DATA / "tumor_masks" / f"{r['image_id']}.png") > 127,
                       "Kidney": int(r["kidney"]), "Tumor": int(r["tumor"])})
    return images


# ---------------------------------------------------------------- Phase 1
def phase1(images):
    rows = []
    for im in images:
        body = p1.body_mask(im["original"])
        ring = p1.surrounding_ring(im["kidney"], body)
        im["enh"] = {}
        for name in p1.ALGORITHMS:
            out = p1.enhance(im["original"], name)          # always from the ORIGINAL image
            im["enh"][name] = out
            rows.append({"algorithm": name, "psnr": p1.psnr(im["original"], out), "cnr": p1.cnr(out, im["kidney"], ring)})
        rows.append({"algorithm": "original", "psnr": np.nan, "cnr": p1.cnr(im["original"], im["kidney"], ring)})
        for row in rows[-len(p1.ALGORITHMS) - 1:]:
            row["split"] = im["split"]
    per_image = pd.DataFrame(rows)
    per_image = per_image[per_image["split"] == "train"]        # choose the winner on TRAINING images only
    table = per_image[per_image["algorithm"] != "original"].groupby("algorithm")[["psnr", "cnr"]].mean()
    table = table.loc[list(p1.ALGORITHMS)]
    best, ranks = p1.choose_best(table)
    table["category"] = [p1.ALGORITHMS[n][0] for n in table.index]
    table["rank_psnr"] = table["psnr"].rank(ascending=False).astype(int)
    table["rank_cnr"] = table["cnr"].rank(ascending=False).astype(int)
    table["rank_sum"] = ranks.astype(int)
    table = table.round(3)
    table.to_csv(OUT / "phase1_psnr_cnr.csv")
    cnr_original = per_image[per_image["algorithm"] == "original"]["cnr"].mean()
    print(table.to_string())
    print(f"  original image mean CNR: {cnr_original:.3f}")
    print(f"  -> best (lowest PSNR rank + CNR rank): {best} ({p1.ALGORITHMS[best][1]})")
    for im in images:
        im["enhanced"] = im["enh"][best]
    phase1_figures(images[0], best)
    return table, best, float(cnr_original)


def phase1_figures(im, best):
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    panels = [("Original", im["original"])] + [(p1.ALGORITHMS[n][1] + (" (BEST)" if n == best else ""), im["enh"][n])
                                               for n in p1.ALGORITHMS]
    for ax, (title, img) in zip(axes.flat, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    axes.flat[-1].axis("off")
    fig.suptitle(f"Phase 1: six algorithms, each applied to the original image ({im['id']})")
    fig.tight_layout()
    fig.savefig(OUT / "phase1_all_algorithms.png", dpi=100)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for col, (name, img) in enumerate([("Original", im["original"]), ("HE", im["enh"]["he"]), ("CLAHE", im["enh"]["clahe"])]):
        axes[0, col].hist(img.ravel(), bins=128, color="0.3")
        axes[0, col].set_title(f"{name}: histogram")
        axes[1, col].plot(np.cumsum(np.bincount(img.ravel(), minlength=256)) / img.size)
        axes[1, col].set_title(f"{name}: cumulative histogram")
    fig.tight_layout()
    fig.savefig(OUT / "phase1_histograms.png", dpi=100)
    plt.close(fig)

    shape = im["original"].shape
    c = shape[0] // 2
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    d = np.arange(0, 160)
    axes[0, 0].plot(d, 1 / (1 + (d / p1.BLPF["d0"]) ** (2 * p1.BLPF["n"])), label=f"Butterworth LPF D0={p1.BLPF['d0']} n={p1.BLPF['n']}")
    axes[0, 0].plot(d, p1.GHPF["k1"] + p1.GHPF["k2"] * (1 - np.exp(-d ** 2 / (2 * p1.GHPF["d0"] ** 2))),
                    label=f"Gaussian HPF emphasis D0={p1.GHPF['d0']} k1={p1.GHPF['k1']} k2={p1.GHPF['k2']}")
    axes[0, 0].set_xlabel("D(u,v)")
    axes[0, 0].set_ylabel("H")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].set_title("Filter profiles")
    zoom = slice(c - 120, c + 120)
    panels = [("H Butterworth LPF", p1.butterworth_transfer(shape)[zoom, zoom], None),
              ("H Gaussian HPF emphasis", p1.gaussian_hpf_transfer(shape)[zoom, zoom], None),
              ("log|DFT| original", p1.log_spectrum(im["original"]), (0, 255)),
              ("log|DFT| after Butterworth LPF", p1.log_spectrum(im["enh"]["butterworth"]), (0, 255)),
              ("log|DFT| after Gaussian HPF", p1.log_spectrum(im["enh"]["gaussian_hpf"]), (0, 255)),
              ("Butterworth LPF output", im["enh"]["butterworth"], (0, 255)),
              ("Gaussian HPF output", im["enh"]["gaussian_hpf"], (0, 255))]
    for ax, (title, img, lim) in zip(axes.flat[1:], panels):
        ax.imshow(img, cmap="gray", **({"vmin": lim[0], "vmax": lim[1]} if lim else {}))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "phase1_frequency.png", dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------- Phase 2
def image_dice(enhanced, kidney, method, params):
    return p2.dice(p2.segment(enhanced, method, **params)[0], kidney)


def mean_dice(images, method, params):
    return float(np.mean(Parallel(n_jobs=-1)(delayed(image_dice)(im["enhanced"], im["kidney"], method, params)
                                             for im in images)))


def tune(train, method):
    """One setting at a time, in order; the current value is always included, so Dice never drops."""
    params, rows = dict(p2.DEFAULTS[method]), []
    for name, grid in SWEEP[method].items():
        values = sorted(set(grid) | {params[name]})
        scores = [mean_dice(train, method, {**params, name: v}) for v in values]
        rows += [{"method": method, "param": name, "value": v, "train_dice": round(s, 4)} for v, s in zip(values, scores)]
        params[name] = values[int(np.argmax(scores))]
        print(f"  {method:11s} {name:10s} -> {params[name]}  (train Dice {max(scores):.3f})")
    return params, rows


def overlay(ax, im, pred, title, gt_key="kidney"):
    """Original image with THIN, semi-transparent boundaries: red = our result, green = ground truth."""
    ax.imshow(im["original"], cmap="gray")
    if im[gt_key].any():
        ax.contour(im[gt_key], [0.5], colors="lime", linewidths=0.8, alpha=0.75)
    if pred.any():
        ax.contour(pred, [0.5], colors="red", linewidths=0.8, alpha=0.75)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def grid(images, key, path, title):
    fig, axes = plt.subplots(2, 5, figsize=(22, 9.5))
    for ax, im in zip(axes.flat, images):
        overlay(ax, im, im[key], f"{im['id']}  Dice {p2.dice(im[key], im['kidney']):.2f}  IoU {p2.iou(im[key], im['kidney']):.2f}")
    for ax in axes.flat[len(images):]:
        ax.axis("off")
    fig.suptitle(title + "   (red = segmentation, green = ground truth)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def steps_figure(im, chosen):
    """How each algorithm builds its mask, for the report."""
    img = im["enhanced"]
    body = p1.body_mask(img)
    pl, ps = chosen["log"], chosen["split_merge"]
    response = p2.log_response(img, pl["sigma"])
    edges = p2.strong_edges(response, pl["t"])
    log_final, log_raw, a = p2.segment(img, "log", **pl)
    blocks = p2.quadtree_split(img, ps["min_size"], ps["split_std"])
    sm_final, sm_raw, _ = p2.segment(img, "split_merge", **ps)
    panels = [("LoG response", response, "RdBu"), ("Strong LoG zero-crossings (edges)", edges & body, "gray"),
              ("LoG candidates after morphology", log_raw, "gray"), ("LoG + rule filter", log_final, "gray"),
              ("Quadtree split (block edges)", p2.block_boundaries(blocks), "gray"),
              ("Split-and-merge candidates", sm_raw, "gray"), ("Split-and-merge + rule filter", sm_final, "gray"),
              ("Bone mask + spine centre", p2.bone_mask(img, body, pl["bone_pct"]), "gray")]
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    for ax, (title, data, cmap) in zip(axes.flat, panels):
        ax.imshow(data, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    axes.flat[-1].plot(a["spine_col"], a["spine_row"], "c+", ms=16, mew=2)
    fig.tight_layout()
    fig.savefig(OUT / "phase2_steps.png", dpi=100)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    for ax, (name, se) in zip(axes, p2.structuring_elements(pl["open_r"], pl["close_r"]).items()):
        ax.imshow(se, cmap="gray", vmin=0, vmax=1)
        ax.set_title(name, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "phase2_structuring_elements.png", dpi=100)
    plt.close(fig)


def candidates_figure(images, method, params):
    """For the critical analysis: every candidate blob (yellow), the blob(s) kept (red), ground
    truth (green), the kidney search zone (blue) and the spine centre (cyan +)."""
    fig, axes = plt.subplots(2, 5, figsize=(22, 9.5))
    for ax, im in zip(axes.flat, images):
        final, raw, a = p2.segment(im["enhanced"], method, **params)
        ax.imshow(im["original"], cmap="gray")
        for m, colour in ((p2.kidney_zone(im["original"].shape, a), "deepskyblue"), (raw, "yellow"),
                          (im["kidney"], "lime"), (final, "red")):
            if m.any():
                ax.contour(m, [0.5], colors=colour, linewidths=0.8, alpha=0.8)
        ax.plot(a["spine_col"], a["spine_row"], "c+", ms=12, mew=2)
        ax.set_title(im["id"], fontsize=9)
        ax.axis("off")
    for ax in axes.flat[len(images):]:
        ax.axis("off")
    fig.suptitle("blue = search zone, yellow = candidates, red = kept, green = ground truth, + = spine")
    fig.tight_layout()
    fig.savefig(OUT / "phase2_candidates.png", dpi=100)
    plt.close(fig)


def phase2(images):
    train = [im for im in images if im["split"] == "train"]
    test = [im for im in images if im["split"] == "test"]
    chosen, sweep_rows = {}, []
    for method in p2.METHODS:
        chosen[method], rows = tune(train, method)
        sweep_rows += rows
    pd.DataFrame(sweep_rows).to_csv(OUT / "phase2_tuning.csv", index=False)

    rows = []
    for im in images:
        row = {"image_id": im["id"], "case": im["case"], "split": im["split"]}
        for method in p2.METHODS:
            im[f"pred_{method}"] = p2.segment(im["enhanced"], method, **chosen[method])[0]
            row[f"dice_{method}"] = p2.dice(im[f"pred_{method}"], im["kidney"])
            row[f"iou_{method}"] = p2.iou(im[f"pred_{method}"], im["kidney"])
        rows.append(row)
    per_image = pd.DataFrame(rows)
    per_image.round(4).to_csv(OUT / "phase2_per_image.csv", index=False)
    cols = [c for c in per_image.columns if c.startswith(("dice", "iou"))]
    summary = per_image.groupby("split")[cols].mean()
    summary = summary.round(4)
    summary.to_csv(OUT / "phase2_dice_iou.csv")
    print(summary.to_string())

    final = max(p2.METHODS, key=lambda m: summary.loc["train", f"dice_{m}"])
    print(f"  -> final segmentation (best training Dice): {final} ({NAMES[final]})")
    (OUT / "masks").mkdir(exist_ok=True)
    (OUT / "overlays").mkdir(exist_ok=True)
    for im in images:
        im["final"] = im[f"pred_{final}"]
        Image.fromarray((im["final"] * 255).astype(np.uint8)).save(OUT / "masks" / f"{im['id']}.png")
        fig, ax = plt.subplots(figsize=(5, 5))
        overlay(ax, im, im["final"], f"{im['id']}  Dice {p2.dice(im['final'], im['kidney']):.2f}")
        fig.savefig(OUT / "overlays" / f"{im['id']}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
    for method in p2.METHODS:
        grid(test, f"pred_{method}", OUT / f"phase2_test_overlays_{method}.png", f"{NAMES[method]}: 10 test images")
    worst = per_image.nsmallest(10, f"dice_{final}")["image_id"].tolist()
    worst_images = [im for im in images if im["id"] in worst]
    grid(worst_images, f"pred_{final}", OUT / "phase2_worst_10.png", f"{NAMES[final]}: 10 lowest-Dice images")
    candidates_figure(worst_images, final, chosen[final])
    steps_figure(train[0], chosen)
    return chosen, summary, final


# ---------------------------------------------------------------- Phase 3
def load_no_kidney():
    """The 15 real CT slices with NO kidney (dataset/no_kidney, made by get_no_kidney_images.py).
    Phase 3 only: they are not used to pick the Phase 1 algorithm or to tune / score Phase 2."""
    labels = pd.read_csv(DATA / "no_kidney" / "labels.csv")
    return [{"id": r["image_id"], "case": int(r["case"]), "slice": int(r["slice_z"]), "split": r["split"],
             "position": r["position"],
             "original": read_png(DATA / "no_kidney" / r["split"] / "images" / f"{r['image_id']}.png")}
            for _, r in labels.iterrows()]


def segment_no_kidney(no_kidney, best, final, params):
    """Same final pipeline as every kidney image: Phase 1 winner -> Phase 2 final method.
    Saves the predicted masks + overlays so you can see what the pipeline outlines without a kidney."""
    (OUT / "no_kidney").mkdir(exist_ok=True)
    for im in no_kidney:
        im["final"] = p2.segment(p1.enhance(im["original"], best), final, **params)[0]
        Image.fromarray((im["final"] * 255).astype(np.uint8)).save(OUT / "no_kidney" / f"{im['id']}_mask.png")
    fig, axes = plt.subplots(3, 5, figsize=(17, 12.5))
    for ax, im in zip(axes.flat, no_kidney):
        ax.imshow(im["original"], cmap="gray")
        if im["final"].any():
            ax.contour(im["final"], [0.5], colors="red", linewidths=0.8)
        ax.set_title(f"{im['id']} ({im['split']})\nsegmented area {int(im['final'].sum())} px", fontsize=8)
        ax.axis("off")
    fig.suptitle("No-kidney images: what the final segmentation outlines (red)")
    fig.tight_layout()
    fig.savefig(OUT / "phase3_no_kidney_segmentation.png", dpi=90)
    plt.close(fig)
    empty = sum(not im["final"].any() for im in no_kidney)
    print(f"  no-kidney images: {len(no_kidney)} segmented, {empty} came out empty, "
          f"{len(no_kidney) - empty} outlined something (not a kidney)")


def phase3(images, no_kidney):
    """Shared group columns: one row per image made by p3.make_row(): the 50 kidney images
    plus the 15 real no-kidney images (has_kidney = 0, has_tumor = 0)."""
    rows = [p3.make_row(im["case"], int(im["id"].split("_z")[1]), im["original"], im["final"],
                        im["Kidney"], im["Tumor"], split=im["split"], image_id=im["id"]) for im in images]
    rows += [p3.make_row(im["case"], im["slice"], im["original"], im["final"], 0, 0,
                         split=im["split"], image_id=im["id"]) for im in no_kidney]
    table = pd.DataFrame(rows)[p3.COLUMNS]
    table.round(5).to_csv(OUT / "phase3_features.csv", index=False)
    results, models = {}, {}
    for target in p3.LABEL_COLUMNS:
        model, pred, metrics = p3.train_and_test(table, target)
        results[target], models[target] = metrics, model
        print(f"  {target}: accuracy {metrics['accuracy']:.3f}  recall {metrics['recall']:.3f}  "
              f"specificity {metrics['specificity']:.3f}  F1 {metrics['f1']:.3f}  (CV {metrics['cv_accuracy']:.3f})")
        cm = metrics["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=14)
        ax.set_xticks([0, 1], ["no", "yes"])
        ax.set_yticks([0, 1], ["no", "yes"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("ground truth")
        ax.set_title(f"SVM: {target} (test rows)")
        fig.tight_layout()
        fig.savefig(OUT / f"phase3_confusion_{target}.png", dpi=110)
        plt.close(fig)
    joblib.dump(models, OUT / "phase3_svm_models.joblib")
    save_phase3_metrics(results)
    save_feature_importance(table, models)
    compare_classifiers(table)
    return results


def compare_classifiers(table):
    """Lab practical comparison: the same 9 classical classifiers, same 52 training / 13 test rows.
    The tuned SVM above stays the main model; this table is for the report."""
    rows = []
    for target in p3.LABEL_COLUMNS:
        for r in p3.compare_classifiers(table, target):
            rows.append(r)
            print(f"    {target:10s} {r['model']:24s} CV {r['cv_accuracy']:.3f}  test acc {r['accuracy']:.3f}  F1 {r['f1']:.3f}")
    comp = pd.DataFrame(rows).round(4)
    comp.to_csv(OUT / "phase3_classifier_comparison.csv", index=False)

    metrics = ["cv_accuracy", "accuracy", "precision", "recall", "f1"]
    fig, axes = plt.subplots(len(p3.LABEL_COLUMNS), 1, figsize=(13, 5 * len(p3.LABEL_COLUMNS)))
    for ax, target in zip(np.atleast_1d(axes), p3.LABEL_COLUMNS):
        part = comp[comp["target"] == target].set_index("model")[metrics]
        part.plot.bar(ax=ax, width=0.8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("score")
        ax.set_xlabel("")
        ax.set_title(f"{target}: 9 classifiers (CV = 5-fold on training rows, others = 13 test rows)")
        ax.tick_params(axis="x", rotation=30)
        ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout()
    fig.savefig(OUT / "phase3_classifier_comparison.png", dpi=110)
    plt.close(fig)


def save_phase3_metrics(results):
    """Classifier results as a CSV (one row per label), next to phase2_dice_iou.csv."""
    cols = ["target", "accuracy", "recall", "specificity", "precision", "f1", "cv_accuracy", "n_train", "n_test"]
    rows = []
    for m in results.values():
        (tn, fp), (fn, tp) = m["confusion_matrix"]
        rows.append({c: m[c] for c in cols} | {"TN": tn, "FP": fp, "FN": fn, "TP": tp,   # confusion matrix counts (test rows)
                                               "best_C": m["best_params"]["C"], "best_gamma": m["best_params"]["gamma"]})
    pd.DataFrame(rows).round(4).to_csv(OUT / "phase3_metrics.csv", index=False)


def save_feature_importance(table, models, top=15):
    """Permutation importance for each SVM -> phase3_feature_importance.csv + bar chart (both targets).
    Training rows (52) are used for the ranking; the 13 test rows are too few to rank 30 features,
    so their values are saved in the CSV only."""
    rows = []
    for target, model in models.items():
        train_imp = p3.feature_importance(model, table, target, "train")
        test_imp = p3.feature_importance(model, table, target, "test")
        for f in p3.FEATURES:
            rows.append({"target": target, "feature": f,
                         "train_mean": train_imp[f][0], "train_std": train_imp[f][1],
                         "test_mean": test_imp[f][0], "test_std": test_imp[f][1]})
    imp = pd.DataFrame(rows).sort_values(["target", "train_mean"], ascending=[True, False])
    imp.round(4).to_csv(OUT / "phase3_feature_importance.csv", index=False)

    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 6))
    for ax, target in zip(np.atleast_1d(axes), models):
        part = imp[imp["target"] == target].head(top)[::-1]
        ax.barh(part["feature"], part["train_mean"], xerr=part["train_std"], color="#4C78A8", capsize=2)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_xlabel("drop in accuracy when shuffled (training rows, 30 repeats)")
        ax.set_title(f"{target} SVM: top {top} of {len(p3.FEATURES)} features")
    fig.suptitle("Phase 3 permutation feature importance")
    fig.tight_layout()
    fig.savefig(OUT / "phase3_feature_importance.png", dpi=110)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    images = load_images()
    n_train = sum(im["split"] == "train" for im in images)
    print(f"{len(images)} images: {n_train} train, {len(images) - n_train} test")
    print("Phase 1: six algorithms on the original image (averages over the 40 training images)")
    p1_table, best, cnr_original = phase1(images)
    print("Phase 2: tuning on the 40 training images, then Dice / IoU")
    chosen, summary, final = phase2(images)
    print("Phase 3: per-image features + SVM (50 kidney images + 15 no-kidney images)")
    no_kidney = load_no_kidney()
    segment_no_kidney(no_kidney, best, final, chosen[final])
    p3_results = phase3(images, no_kidney)
    metrics = {"phase1_best": best, "phase1_table": p1_table.reset_index().to_dict("records"),
               "phase1_original_cnr": cnr_original, "phase2_settings": chosen, "phase2_final": final,
               "phase2_dice_iou": summary.reset_index().to_dict("records"), "phase3": p3_results}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    (OUT / "settings.json").write_text(json.dumps({"enhancement": best, "segmentation": final,
                                                   "params": chosen[final]}, indent=2, default=float))
    tr, t = summary.loc["train"], summary.loc["test"]
    print(f"\nFINAL ({NAMES[final]}): training Dice {tr[f'dice_{final}']:.3f} (IoU {tr[f'iou_{final}']:.3f})"
          f"  | test Dice {t[f'dice_{final}']:.3f} (IoU {t[f'iou_{final}']:.3f})")
    print(f"Everything is in {OUT}")


if __name__ == "__main__":
    main()
