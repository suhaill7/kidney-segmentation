"""Quick checks on synthetic images.  Run:  python -m pytest -q"""
import numpy as np
import pandas as pd

import phase1_enhance as p1
import phase2_segment as p2
import phase3_classify as p3


def fake_slice(seed=0):
    """Grey 0-255 abdomen: body, bright spine at the back, two kidneys beside it, liver in front."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:512, :512]
    img = np.zeros((512, 512))
    body = ((yy - 256) / 180) ** 2 + ((xx - 256) / 220) ** 2 < 1
    img[body] = 120
    spine = (yy - 330) ** 2 + (xx - 256) ** 2 < 28 ** 2
    kidneys = (((yy - 310) / 40) ** 2 + ((xx - 160) / 28) ** 2 < 1) | (((yy - 310) / 40) ** 2 + ((xx - 352) / 28) ** 2 < 1)
    liver = ((yy - 170) / 60) ** 2 + ((xx - 190) / 80) ** 2 < 1
    img[liver], img[kidneys], img[spine] = 150, 190, 250
    return np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8), kidneys


def test_each_algorithm_runs_on_original():
    img, _ = fake_slice()
    for name in p1.ALGORITHMS:
        out = p1.enhance(img, name)
        assert out.shape == img.shape and out.dtype == np.uint8


def test_filter_shapes():
    h = p1.butterworth_transfer((64, 64), d0=10, n=2)
    assert h[32, 32] == 1.0 and abs(h[32, 42] - 0.5) < 1e-9
    g = p1.gaussian_hpf_transfer((64, 64), d0=10, k1=1.0, k2=0.5)
    assert g[32, 32] == 1.0 and g[32, 63] > 1.45          # boosts high frequencies


def test_choose_best_rank_rule():
    t = pd.DataFrame({"psnr": [30, 20, 25], "cnr": [2.0, 4.0, 3.0]}, index=["a", "b", "c"])
    best, _ = p1.choose_best(t)
    assert best == "b"                    # rank sums a 1+3, b 3+1, c 2+2 all tie at 4 -> highest CNR wins
    t2 = pd.DataFrame({"psnr": [30, 20], "cnr": [3.0, 2.0]}, index=["a", "b"])
    assert p1.choose_best(t2)[0] == "a"


def test_both_segmentations_find_kidneys():
    img, kidneys = fake_slice()
    for method in p2.METHODS:
        mask = p2.segment(img, method)[0]
        assert p2.dice(mask, kidneys) > 0.8, method


def test_small_hole_fill_does_not_fill_abdomen():
    ring = np.zeros((200, 200), bool)
    yy, xx = np.mgrid[:200, :200]
    r2 = (yy - 100) ** 2 + (xx - 100) ** 2
    ring[(r2 < 90 ** 2) & (r2 > 85 ** 2)] = True
    assert p2.fill_small_holes(ring).sum() == ring.sum()


def test_features_and_zero_rows():
    img, kidneys = fake_slice()
    f = p3.extract(img, kidneys)
    assert len(f) == len(p3.FEATURES) >= 10 and all(np.isfinite(f))
    assert p3.extract(img, np.zeros_like(kidneys)) == [0.0] * len(p3.FEATURES)
    zeros = p3.zero_rows()
    assert 10 <= len(zeros) <= 20 and all(r["Kidney"] == 0 and r["Tumor"] == 0 for r in zeros)
