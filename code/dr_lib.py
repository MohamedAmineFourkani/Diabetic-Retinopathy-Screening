"""Image preprocessing shared by training and serving (report section 5.2)."""
import cv2
import numpy as np

METHODS = ("none", "ben_graham", "clahe")


def load_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def crop_to_retina(img, tol=10):
    """Crop to the bounding box of the non-black pixels."""
    mask = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > tol
    if not mask.any():
        return img
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def pad_to_square(img):
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.zeros((s, s, 3), dtype=img.dtype)
    y, x = (s - h) // 2, (s - w) // 2
    out[y:y + h, x:x + w] = img
    return out


def retina_mask(img, tol=10):
    """True where the pixel belongs to the retina (not the black background or padding)."""
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > tol


def ben_graham(img, tol=10):
    """Subtract the local average colour (Graham 2015), computed over retina pixels only.

    A plain Gaussian blur mixes the black background into the local average, which
    leaves bright bands along every edge of the retina (including the flat edges of
    retinas cut off by the camera frame). Dividing the blurred image by the blurred
    mask averages retina pixels only, so no band appears.
    """
    size = img.shape[0]
    sigma = size / 30
    mask = retina_mask(img, tol).astype(np.float32)
    f = img.astype(np.float32)
    local_sum = cv2.GaussianBlur(f * mask[..., None], (0, 0), sigma)
    local_weight = cv2.GaussianBlur(mask, (0, 0), sigma)[..., None]
    local_mean = local_sum / np.maximum(local_weight, 1e-3)
    out = np.clip(4 * f - 4 * local_mean + 128, 0, 255).astype(np.uint8)
    k = max(3, size // 64) | 1  # shave a few pixels off the anti-aliased edge
    keep = cv2.erode(mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    out[~keep] = 0
    return out


def clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def preprocess(img_rgb, size=384, method="ben_graham"):
    """RGB uint8 image of any size -> RGB uint8 image of shape (size, size, 3)."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    img = pad_to_square(crop_to_retina(img_rgb))
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    if method == "ben_graham":
        img = ben_graham(img)
    elif method == "clahe":
        img = clahe(img)
    return img