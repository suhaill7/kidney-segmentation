"""Phase 1 - Image enhancement (Kidney 2 - Suhail).

Six algorithms, each applied INDEPENDENTLY to the ORIGINAL grey-scale image (no chaining):
  Spatial   : bilateral filter            | Gaussian smoothing
  Histogram : histogram equalisation (HE) | CLAHE
  Frequency : Butterworth low-pass (BLPF) | Gaussian high-pass (high-frequency emphasis)

Each output is scored with PSNR and CNR, averaged over all images. The best one (rule in
choose_best) is the only image passed on to Phase 2.
No HU values are used anywhere: the input is the 0-255 PNG made by get_my_images.py.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import label

# ---------------------------------------------------------------- settings (one place, all commented)
BILATERAL = {"d": 7,              # neighbourhood diameter in pixels
             "sigma_color": 40,   # grey-level difference that still counts as "similar"; higher = smooths across more edges
             "sigma_space": 5}    # spatial reach of the weights; higher = smoother
GAUSSIAN_SIGMA = 1.5              # Gaussian smoothing: higher sigma = stronger blur
CLAHE = {"clip": 2.0,             # contrast limit per tile; higher = stronger contrast, more noise
         "tiles": 8}              # image split into tiles x tiles regions, each equalised separately
BLPF = {"d0": 40,                 # Butterworth cut-off radius; lower = removes more detail/noise
        "n": 3}                   # Butterworth order; higher = sharper cut-off (more ringing)
GHPF = {"d0": 30,                 # Gaussian high-pass cut-off; frequencies above ~d0 are boosted
        "k1": 1.0,                # keeps the original image (k1 = 1) ...
        "k2": 0.5}                # ... and adds k2 x the high frequencies (edges); higher k2 = sharper, noisier

ALGORITHMS = {  # name -> (category, short description)
    "bilateral":    ("spatial",   "Bilateral filter"),
    "gaussian":     ("spatial",   "Gaussian smoothing"),
    "he":           ("histogram", "Histogram equalisation"),
    "clahe":        ("histogram", "CLAHE"),
    "butterworth":  ("frequency", "Butterworth low-pass"),
    "gaussian_hpf": ("frequency", "Gaussian high-pass (high-frequency emphasis)"),
}


# ---------------------------------------------------------------- spatial domain
def bilateral(img):
    """Weights each neighbour by distance AND grey-level similarity: noise inside the kidney is
    averaged, but pixels across the kidney edge (very different grey level) barely mix."""
    return cv2.bilateralFilter(img, BILATERAL["d"], BILATERAL["sigma_color"], BILATERAL["sigma_space"])


def gaussian_smooth(img):
    """Weights neighbours by distance only: smooths noise and edges alike."""
    return cv2.GaussianBlur(img, (0, 0), GAUSSIAN_SIGMA)


# ---------------------------------------------------------------- histogram
def hist_eq(img):
    """Global histogram equalisation: spreads the grey levels so the cumulative histogram is a straight line."""
    return cv2.equalizeHist(img)


def clahe(img):
    """Contrast Limited Adaptive Histogram Equalisation: equalises each tile separately, with the
    histogram clipped at CLAHE['clip'] so noise in flat areas is not blown up."""
    return cv2.createCLAHE(clipLimit=CLAHE["clip"], tileGridSize=(CLAHE["tiles"], CLAHE["tiles"])).apply(img)


# ---------------------------------------------------------------- frequency domain
def distance_grid(shape):
    """D(u, v): distance of each frequency from the centre of the shifted spectrum."""
    rows, cols = shape
    u = np.arange(rows) - rows // 2
    v = np.arange(cols) - cols // 2
    return np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)


def butterworth_transfer(shape, d0=BLPF["d0"], n=BLPF["n"]):
    """H(u, v) = 1 / (1 + (D / D0)^(2n))."""
    return 1.0 / (1.0 + (distance_grid(shape) / d0) ** (2 * n))


def gaussian_hpf_transfer(shape, d0=GHPF["d0"], k1=GHPF["k1"], k2=GHPF["k2"]):
    """High-frequency emphasis: H(u, v) = k1 + k2 * (1 - exp(-D^2 / (2 D0^2))).
    The bracket is the Gaussian high-pass filter; k1 keeps the original image underneath so the
    result is a sharpened image rather than an edge map."""
    return k1 + k2 * (1.0 - np.exp(-distance_grid(shape) ** 2 / (2.0 * d0 ** 2)))


def apply_frequency_filter(img, h):
    """DFT -> shift the zero frequency to the centre -> multiply by H -> shift back -> inverse DFT."""
    spectrum = np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))
    out = np.real(np.fft.ifft2(np.fft.ifftshift(spectrum * h)))
    return np.clip(out, 0, 255).astype(np.uint8)


def butterworth_lowpass(img):
    """Butterworth low-pass: keeps the slowly varying content (organs), attenuates fine noise.
    Order n controls how sharply it cuts at D0 (H = 0.5 exactly at D = D0)."""
    return apply_frequency_filter(img, butterworth_transfer(img.shape))


def gaussian_highpass(img):
    """Gaussian high-pass used for sharpening (high-frequency emphasis): boosts edges such as the
    kidney outline. No ringing, because the Gaussian has no sharp cut-off."""
    return apply_frequency_filter(img, gaussian_hpf_transfer(img.shape))


def log_spectrum(img):
    """Centred log-magnitude spectrum of the 2D DFT, scaled to 0-255 for display."""
    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))))
    return (mag / mag.max() * 255).astype(np.uint8)


FUNCTIONS = {"bilateral": bilateral, "gaussian": gaussian_smooth, "he": hist_eq, "clahe": clahe,
             "butterworth": butterworth_lowpass, "gaussian_hpf": gaussian_highpass}


def enhance(img, name):
    """Apply ONE algorithm to the ORIGINAL image."""
    return FUNCTIONS[name](img)


# ---------------------------------------------------------------- body mask + metrics
def body_mask(img):
    """The patient: brighter than air (half of the Otsu threshold), largest blob, holes filled.
    Removes the air around the patient and the scanner table."""
    parts = label(img > 0.5 * threshold_otsu(img))
    if parts.max() == 0:
        return np.zeros(img.shape, bool)
    largest = np.argmax(np.bincount(parts.ravel())[1:]) + 1
    return ndi.binary_fill_holes(parts == largest)


def psnr(original, enhanced):
    """Peak signal-to-noise ratio (dB) of the enhanced image against the original.
    HIGHER = closer to the original (less distortion)."""
    mse = np.mean((original.astype(np.float64) - enhanced.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def surrounding_ring(mask, body, width=10):
    """Band of tissue just outside the kidney (inside the body): the background for CNR."""
    return ndi.binary_dilation(mask, iterations=width) & ~mask & body


def cnr(img, roi, background):
    """Contrast-to-noise ratio: |mean(kidney) - mean(surroundings)| / std(surroundings).
    HIGHER = kidney stands out more from the tissue around it. The ground-truth mask is used here
    only to MEASURE the enhancement, never as an input to any algorithm."""
    a, b = img[roi].astype(np.float64), img[background].astype(np.float64)
    return float(abs(a.mean() - b.mean()) / (b.std() + 1e-8))


def choose_best(table):
    """Pick the best algorithm from the mean PSNR / CNR table (pandas DataFrame indexed by name).
    The two metrics measure different things (PSNR: faithfulness to the original, CNR: how well
    the kidney stands out), so neither alone decides. Rule: rank the algorithms on each metric
    (1 = best, higher value is better for both), add the two ranks, lowest sum wins; a tie goes
    to the higher CNR, because Phase 2 needs the kidney to stand out."""
    ranks = table["psnr"].rank(ascending=False) + table["cnr"].rank(ascending=False)
    order = sorted(table.index, key=lambda n: (ranks[n], -table.loc[n, "cnr"]))
    return order[0], ranks
