import numpy as np
import cv2


def load_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float64) / 255.0


def gaussian_kernel1d(sigma, truncate=3.0):
    r = max(1, int(np.ceil(truncate * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-x ** 2 / (2.0 * sigma ** 2))
    return k / k.sum()


def convolve1d(img, kernel, axis):
    r = len(kernel) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    p = np.pad(img, pad, mode="reflect")
    n = img.shape[axis]
    out = np.zeros(img.shape, dtype=np.float64)
    for i, w in enumerate(kernel):
        sl = [slice(None), slice(None)]
        sl[axis] = slice(i, i + n)
        out += w * p[tuple(sl)]
    return out


def gaussian_blur(img, sigma):
    if sigma <= 0:
        return img.astype(np.float64)
    k = gaussian_kernel1d(sigma)
    return convolve1d(convolve1d(img, k, axis=0), k, axis=1)


def gradient(img):
    p = np.pad(img, 1, mode="edge")
    ix = (p[1:-1, 2:] - p[1:-1, :-2]) * 0.5
    iy = (p[2:, 1:-1] - p[:-2, 1:-1]) * 0.5
    return ix, iy


def max_filter(img, radius):
    size = 2 * radius + 1
    p = np.pad(img, radius, mode="constant", constant_values=-np.inf)
    h, w = img.shape
    rows = np.full((h + 2 * radius, w), -np.inf)
    for i in range(size):
        rows = np.maximum(rows, p[:, i:i + w])
    out = np.full((h, w), -np.inf)
    for i in range(size):
        out = np.maximum(out, rows[i:i + h, :])
    return out
