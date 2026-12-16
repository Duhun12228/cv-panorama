import numpy as np


def normalize_points(pts):
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2.0) / max(d, 1e-12)
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def apply_h(H, pts):
    p = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    return p[:, :2] / p[:, 2:3]


def dlt(src, dst, normalize=True):
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    if normalize:
        T1, T2 = normalize_points(src), normalize_points(dst)
        src, dst = apply_h(T1, src), apply_h(T2, dst)
    n = len(src)
    x, y = src[:, 0], src[:, 1]
    u, v = dst[:, 0], dst[:, 1]
    z, o = np.zeros(n), np.ones(n)
    A = np.empty((2 * n, 9))
    A[0::2] = np.column_stack([-x, -y, -o, z, z, z, u * x, u * y, u])
    A[1::2] = np.column_stack([z, z, z, -x, -y, -o, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    if normalize:
        H = np.linalg.inv(T2) @ H @ T1
    return H / H[2, 2]


def transfer_error(H, src, dst):
    return np.linalg.norm(apply_h(H, src) - dst, axis=1)


def is_degenerate(p):
    for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        area = abs((p[b, 0] - p[a, 0]) * (p[c, 1] - p[a, 1]) - (p[b, 1] - p[a, 1]) * (p[c, 0] - p[a, 0]))
        if area < 1.0:
            return True
    return False


def iterations_needed(inlier_ratio, sample_size=4, confidence=0.99):
    w = inlier_ratio ** sample_size
    if w <= 0:
        return np.inf
    if w >= 1:
        return 1
    return int(np.ceil(np.log(1 - confidence) / np.log(1 - w)))


def ransac_homography(src, dst, n_iter=500, thresh=3.0, normalize=True, refit=True, seed=None):
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    n = len(src)
    rng = np.random.default_rng(seed)
    best_inl, best_H = np.zeros(n, bool), None
    if n >= 4:
        for _ in range(n_iter):
            idx = rng.choice(n, 4, replace=False)
            if is_degenerate(src[idx]) or is_degenerate(dst[idx]):
                continue
            H = dlt(src[idx], dst[idx], normalize)
            if not np.all(np.isfinite(H)):
                continue
            with np.errstate(all="ignore"):
                inl = transfer_error(H, src, dst) < thresh
            if inl.sum() > best_inl.sum():
                best_inl, best_H = inl, H
    H_sample = best_H
    H_final, inliers = H_sample, best_inl
    if refit and H_sample is not None and best_inl.sum() >= 4:
        H_final = dlt(src[best_inl], dst[best_inl], normalize)
        inliers = transfer_error(H_final, src, dst) < thresh
    info = {
        "n_matches": n,
        "n_inliers": int(inliers.sum()),
        "inlier_ratio": float(inliers.mean()) if n else 0.0,
        "iterations_needed": iterations_needed(inliers.mean() if n else 0.0),
        "H_sample": H_sample,
        "sample_inliers": int(best_inl.sum()),
    }
    return H_final, inliers, info
