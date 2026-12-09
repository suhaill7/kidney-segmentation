"""Phase 2 - Kidney segmentation (Kidney 2 - Suhail).

Input: the best Phase 1 output only (grey-scale 0-255). No HU values; the ground-truth mask is
NEVER an input - it is only used afterwards to compute Dice and IoU.

Two algorithms from two different categories of the segmentation lecture:
  A. Edge based   : Laplacian of Gaussian (LoG, Marr-Hildreth). Strong LoG zero-crossings are the
                    edges; small gaps are closed; every bright region completely enclosed by
                    edges (and not larger than a kidney) becomes a candidate.
  B. Region based : region splitting and merging. Quadtree split of non-uniform blocks, then
                    neighbouring blocks with similar mean grey level are merged.
Both search only inside an anatomical kidney zone beside the spine (found from bone grey levels,
no ground truth), and are followed by the same morphology (custom structuring elements) and the
same fixed rule that keeps one kidney-like blob on each side of the spine.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label, regionprops
from skimage.morphology import diamond, disk

from phase1_enhance import body_mask

MIN_KIDNEY_PIXELS = 150
MAX_HOLE = 3000          # only holes smaller than this are filled (renal pelvis), never the whole abdomen
# Fixed anatomical window, set by hand from kidney anatomy (no ground truth involved): a kidney's
# centre lies 10-42% of the body height to the side of the spine's centre, between 30% of the body
# height in front of it and 15% behind it, and covers 150-15000 pixels in a 512 x 512 slice.
WINDOW = {"dx_min": 0.10, "dx_max": 0.42, "dy_min": -0.30, "dy_max": 0.15,
          "area_min": 150, "area_max": 15000}
# Typical kidney centre relative to the spine (fractions of body height), set by hand from anatomy:
# about a quarter of the body height to the side, roughly level with the vertebral body.
KIDNEY_CENTRE = {"dx": 0.25, "dy": -0.05}
POSITION_SPREAD = 0.12      # how quickly a blob's score drops with distance from KIDNEY_CENTRE
MIN_INSIDE_ZONE = 0.8

DEFAULTS = {
    "log": {"sigma": 3.0,        # Gaussian scale of the LoG; larger = fewer, smoother edges
            "t": 0.2,            # edge strength needed (fraction of the strongest crossing); higher = fewer edges
            "gap_r": 2,          # closing radius that joins broken edge contours
            "zone_fit": 0.0,     # 0 = cut blobs at the kidney-zone border; 0.5 / 0.8 = keep whole blobs that are that much inside
            "min_pct": 50,       # enclosed region must be brighter (mean) than this percentile of the kidney zone
            "bone_pct": 99.0,    # grey levels above this body percentile count as bone
            "open_r": 2, "close_r": 3},
    "split_merge": {"zone_fit": 0.0,    # see "log"
                    "min_size": 8,      # smallest block the quadtree may split down to (pixels)
                    "split_std": 6.0,   # a block is split if its grey-level std is above this
                    "merge_diff": 10.0, # neighbouring regions merge if their mean grey levels differ less
                    "min_pct": 50, "bone_pct": 99.0, "open_r": 2, "close_r": 3},
}


# ---------------------------------------------------------------- helpers
def remove_small_objects(mask, min_pixels=MIN_KIDNEY_PIXELS):
    parts = label(mask)
    keep = np.bincount(parts.ravel()) >= min_pixels
    keep[0] = False
    return keep[parts]


def cross_se(r=2):
    """Hand-built plus-shaped structuring element."""
    se = np.zeros((2 * r + 1, 2 * r + 1), bool)
    se[r, :] = se[:, r] = True
    return se


def structuring_elements(open_r=2, close_r=3):
    return {f"diamond r={open_r} (opening)": diamond(max(open_r, 1)),
            f"disk r={close_r} (closing)": disk(max(close_r, 1)),
            "cross r=2 (bone clean-up)": cross_se(2)}


def fill_small_holes(mask, max_hole=MAX_HOLE):
    """Fill only holes up to max_hole pixels. A plain hole fill would also fill the whole abdomen,
    because the abdominal wall forms a closed bright ring."""
    holes = label(ndi.binary_fill_holes(mask) & ~mask)
    small = np.bincount(holes.ravel()) <= max_hole
    small[0] = False
    return mask | small[holes]


def refine(mask, open_r=2, close_r=3):
    """Opening (diamond) cuts thin bridges to bowel / vessels; closing (disk) bridges small gaps;
    small-hole filling closes the darker renal pelvis; tiny blobs are removed."""
    if open_r:
        mask = ndi.binary_opening(mask, structure=diamond(open_r))
    if close_r:
        mask = ndi.binary_closing(mask, structure=disk(close_r))
    return remove_small_objects(fill_small_holes(mask))


def bone_mask(img, body, pct=99.0, max_hole=5000):
    """Bone from GREY LEVELS: the brightest pct-percentile of the body. The spongy inside of a
    vertebra is darker than its shell, so small holes enclosed by bone are filled in."""
    bone = ndi.binary_closing(img >= np.percentile(img[body], pct), structure=cross_se(2)) & body
    holes = label(ndi.binary_fill_holes(bone) & ~bone)
    small = np.bincount(holes.ravel()) < max_hole
    small[0] = False
    return ndi.binary_dilation(bone | small[holes], iterations=2)


def anatomy(img, body=None, bone_pct=99.0):
    """Spine centre (row, col) and body height. Spine = biggest bone blob near the body midline in
    the back half of the body; if none is found a typical position is assumed."""
    body = body_mask(img) if body is None else body
    rows, cols = np.where(body)
    top, height = rows.min(), rows.max() - rows.min() + 1
    mid, width = (cols.min() + cols.max()) / 2, cols.max() - cols.min() + 1
    best, spine = 0, (top + 0.7 * height, mid)
    for r in regionprops(label(bone_mask(img, body, bone_pct))):
        cy, cx = r.centroid
        if abs(cx - mid) < 0.15 * width and cy > top + 0.5 * height and r.area > best:
            best, spine = r.area, (cy, cx)
    return {"spine_row": spine[0], "spine_col": spine[1], "height": height}


def kidney_zone(shape, a, window=WINDOW):
    """Anatomical search zone: every pixel whose position relative to the spine is inside the
    window (beside the spine, not in front of the abdomen). Built from the spine only - no ground truth."""
    rows, cols = np.mgrid[:shape[0], :shape[1]]
    dx = np.abs(cols - a["spine_col"]) / a["height"]
    dy = (rows - a["spine_row"]) / a["height"]
    return (dx >= window["dx_min"]) & (dx <= window["dx_max"]) & (dy >= window["dy_min"]) & (dy <= window["dy_max"])


def rule_filter(mask, a, window=WINDOW):
    """Keep at most one blob on each side of the spine: among blobs of kidney-like size whose
    centre lies in the window, the one with the highest score = area x closeness to the typical
    kidney position (so a big spleen or bowel loop at the edge of the zone loses to the kidney)."""
    best = {}
    parts = label(mask)
    for r in regionprops(parts):
        cy, cx = r.centroid
        dx, dy = abs(cx - a["spine_col"]) / a["height"], (cy - a["spine_row"]) / a["height"]
        if r.bbox[1] < a["spine_col"] < r.bbox[3]:
            continue
        if not (window["dx_min"] <= dx <= window["dx_max"] and window["dy_min"] <= dy <= window["dy_max"]
                and window["area_min"] <= r.area <= window["area_max"]):
            continue
        dist2 = (dx - KIDNEY_CENTRE["dx"]) ** 2 + (dy - KIDNEY_CENTRE["dy"]) ** 2
        score = r.area * np.exp(-dist2 / POSITION_SPREAD ** 2)
        side = "left" if cx < a["spine_col"] else "right"
        if score > best.get(side, (0, None))[0]:
            best[side] = (score, r.label)
    return np.isin(parts, [lab for _, lab in best.values()])


# ---------------------------------------------------------------- A. Laplacian of Gaussian (edge based)
def log_response(img, sigma):
    """Laplacian of Gaussian: smooth with a Gaussian of scale sigma, then take the Laplacian."""
    return ndi.gaussian_laplace(img.astype(np.float64), sigma)


def block_boundaries(labels):
    """Pixels where the region label changes (to draw the quadtree blocks or merged regions)."""
    b = np.zeros(labels.shape, bool)
    b[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    b[:-1, :] |= labels[:-1, :] != labels[1:, :]
    return b


def zero_crossings(response):
    """Edge map: pixels where the LoG changes sign against a right or lower neighbour."""
    s = response > 0
    edges = np.zeros_like(s)
    edges[:, :-1] |= s[:, :-1] != s[:, 1:]
    edges[:-1, :] |= s[:-1, :] != s[1:, :]
    return edges


def strong_edges(response, t):
    """Zero-crossings whose strength (LoG jump across the crossing) is at least t x the strongest
    one in the image. Weak crossings come from noise in flat tissue."""
    strength = np.zeros_like(response)
    jump_x = np.abs(response[:, :-1] - response[:, 1:])
    jump_y = np.abs(response[:-1, :] - response[1:, :])
    cross_x = (response[:, :-1] > 0) != (response[:, 1:] > 0)
    cross_y = (response[:-1, :] > 0) != (response[1:, :] > 0)
    strength[:, :-1] = np.where(cross_x, jump_x, 0)
    strength[:-1, :] = np.maximum(strength[:-1, :], np.where(cross_y, jump_y, 0))
    return strength >= t * strength.max()


def segment_log(img, region, sigma=3.0, t=0.2, gap_r=2, level=0.0, **_):
    """Edge-based segmentation: strong LoG zero-crossings -> close small gaps -> every region fully
    enclosed by edges, no bigger than a kidney, whose mean grey level is above the min_pct
    percentile of the body, is a candidate."""
    edges = strong_edges(log_response(img, sigma), t)
    if gap_r:
        edges = ndi.binary_closing(edges, structure=disk(gap_r))
    # 4-connectivity: with 8-connectivity a region would leak diagonally through a thin edge line
    enclosed = label(ndi.binary_fill_holes(edges) & ~edges, connectivity=1)
    if enclosed.max() == 0:
        return np.zeros(img.shape, bool)
    size = np.bincount(enclosed.ravel())
    mean = np.bincount(enclosed.ravel(), weights=img.ravel().astype(np.float64)) / np.maximum(size, 1)
    keep = (size <= WINDOW["area_max"]) & (mean > level)   # level = min_pct percentile of the kidney zone
    keep[0] = False
    return ndi.binary_dilation(keep[enclosed], iterations=1) & region   # give back the edge pixel ring


# ---------------------------------------------------------------- B. region split and merge (region based)
def quadtree_split(img, min_size=8, split_std=6.0):
    """Split the image into square blocks: a block is cut into 4 while its grey-level std is above
    split_std and it is bigger than min_size. Returns a label image (one label per block)."""
    size = 1 << int(np.ceil(np.log2(max(img.shape))))
    padded = np.zeros((size, size), np.float64)
    padded[:img.shape[0], :img.shape[1]] = img
    labels = np.zeros((size, size), np.int32)
    stack, next_label = [(0, 0, size)], 1
    while stack:
        y, x, s = stack.pop()
        block = padded[y:y + s, x:x + s]
        if s > min_size and block.std() > split_std:
            h = s // 2
            stack += [(y, x, h), (y, x + h, h), (y + h, x, h), (y + h, x + h, h)]
        else:
            labels[y:y + s, x:x + s] = next_label
            next_label += 1
    return labels[:img.shape[0], :img.shape[1]]


def merge_regions(img, labels, merge_diff=10.0):
    """Merge neighbouring regions whose current mean grey levels differ by less than merge_diff.
    Pairs are processed from most to least similar (union-find), and the means are updated after
    every merge, so a region cannot drift far from its own grey level by chaining."""
    n = labels.max() + 1
    total = np.bincount(labels.ravel(), weights=img.ravel().astype(np.float64), minlength=n)
    count = np.bincount(labels.ravel(), minlength=n).astype(np.float64)
    pairs = np.concatenate([np.stack([labels[:, :-1].ravel(), labels[:, 1:].ravel()], 1),
                            np.stack([labels[:-1, :].ravel(), labels[1:, :].ravel()], 1)])
    pairs = np.unique(np.sort(pairs[pairs[:, 0] != pairs[:, 1]], axis=1), axis=0)
    means = total / np.maximum(count, 1)
    pairs = pairs[np.argsort(np.abs(means[pairs[:, 0]] - means[pairs[:, 1]]))]
    parent = np.arange(n)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = root(a), root(b)
        if ra != rb and abs(total[ra] / count[ra] - total[rb] / count[rb]) < merge_diff:
            parent[rb] = ra
            total[ra] += total[rb]
            count[ra] += count[rb]
    roots = np.array([root(i) for i in range(n)])
    return roots[labels], total, count


def segment_split_merge(img, region, min_size=8, split_std=6.0, merge_diff=10.0, level=0.0, **_):
    """Split-and-merge regions; candidates = merged regions whose mean grey level is above the
    level (min_pct percentile of the kidney zone)."""
    merged, total, count = merge_regions(img, quadtree_split(img, min_size, split_std), merge_diff)
    region_mean = total / np.maximum(count, 1)
    return (region_mean[merged] > level) & region


# ---------------------------------------------------------------- entry point
METHODS = {"log": segment_log, "split_merge": segment_split_merge}


def keep_inside_zone(mask, zone, min_fraction=MIN_INSIDE_ZONE):
    """Keep whole blobs that lie mostly inside the kidney zone (never crop a blob to the zone)."""
    parts = label(mask)
    inside = np.bincount(parts.ravel(), weights=zone.ravel().astype(np.float64))
    size = np.bincount(parts.ravel())
    keep = inside >= min_fraction * np.maximum(size, 1)
    keep[0] = False
    return keep[parts]


def segment(img, method, **params):
    """Phase 2 on one enhanced image. Returns (final mask, raw candidate mask, anatomy).
    The brightness level (min_pct) is a percentile of the kidney zone, so it adapts to each
    patient's contrast. How the zone is used is the tuned setting zone_fit:
      0    -> the algorithm only sees the zone (blobs are cut at the zone border)
      0.5+ -> the algorithm sees the whole body; whole blobs are kept only if at least that
              fraction of them lies inside the zone (never cut)
    Then the rule picks one blob per side."""
    p = {**DEFAULTS[method], **params}
    body = body_mask(img)
    a = anatomy(img, body, p["bone_pct"])
    tissue = body & ~bone_mask(img, body, p["bone_pct"])
    zone = kidney_zone(img.shape, a)
    if not (zone & tissue).any():
        empty = np.zeros(img.shape, bool)
        return empty, empty, a
    level = np.percentile(img[zone & tissue], p["min_pct"])
    search = tissue & zone if p["zone_fit"] == 0 else tissue
    raw = refine(METHODS[method](img, search, level=level, **p), p["open_r"], p["close_r"])
    if p["zone_fit"] > 0:
        raw = keep_inside_zone(raw, zone, p["zone_fit"])
    return rule_filter(raw, a), raw, a


def dice(pred, gt):
    total = pred.sum() + gt.sum()
    return 1.0 if total == 0 else float(2 * (pred & gt).sum() / total)


def iou(pred, gt):
    union = (pred | gt).sum()
    return 1.0 if union == 0 else float((pred & gt).sum() / union)
