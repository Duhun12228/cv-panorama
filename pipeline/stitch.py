import numpy as np


def chain_homographies(H_pairs, ref):
    n = len(H_pairs) + 1
    M = [None] * n
    M[ref] = np.eye(3)
    for i in range(ref - 1, -1, -1):
        M[i] = M[i + 1] @ H_pairs[i]
        M[i] /= M[i][2, 2]
    for i in range(ref + 1, n):
        M[i] = M[i - 1] @ np.linalg.inv(H_pairs[i - 1])
        M[i] /= M[i][2, 2]
    return M


def project(H, pts):
    p = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    w = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = p[:, :2] / w[:, None]
    return xy, w


def frame_corners(shape):
    h, w = shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)


def canvas_from_homographies(Hs, shapes, ref_shape, limit=1.5):
    rh, rw = ref_shape[:2]
    box = np.array([-limit * rw, -limit * rh, (1 + limit) * rw - 1, (1 + limit) * rh - 1])
    lo, hi = np.array([np.inf, np.inf]), np.array([-np.inf, -np.inf])
    behind = False
    for H, s in zip(Hs, shapes):
        xy, w = project(H, frame_corners(s))
        if np.any(w <= 0):
            behind = True
            continue
        lo, hi = np.minimum(lo, xy.min(axis=0)), np.maximum(hi, xy.max(axis=0))
    full = (np.inf, np.inf) if behind else (float(hi[1] - lo[1] + 1), float(hi[0] - lo[0] + 1))
    if behind:
        lo, hi = box[:2], box[2:]
    lo = np.floor(np.maximum(lo, box[:2]))
    hi = np.ceil(np.minimum(hi, box[2:]))
    shape = (int(hi[1] - lo[1] + 1), int(hi[0] - lo[0] + 1))
    clipped = behind or shape[0] < full[0] or shape[1] < full[1]
    T = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1.0]])
    return [T @ H for H in Hs], shape, {"canvas_full": full, "clipped": bool(clipped)}


def footprint_rows(H, shape, canvas_shape):
    Hc, Wc = canvas_shape
    xy, w = project(H, frame_corners(shape))
    if np.all(w > 0):
        x0 = int(max(np.floor(xy[:, 0].min()), 0))
        x1 = int(min(np.ceil(xy[:, 0].max()), Wc - 1))
        y0 = int(max(np.floor(xy[:, 1].min()), 0))
        y1 = int(min(np.ceil(xy[:, 1].max()), Hc - 1))
    else:
        x0, x1, y0, y1 = 0, Wc - 1, 0, Hc - 1
    return x0, x1, y0, y1


def inverse_map_chunks(H, shape, canvas_shape, chunk=256):
    x0, x1, y0, y1 = footprint_rows(H, shape, canvas_shape)
    if x1 < x0 or y1 < y0:
        return
    Hinv = np.linalg.inv(H)
    h, w = shape[:2]
    for ys0 in range(y0, y1 + 1, chunk):
        ys, xs = np.mgrid[ys0:min(ys0 + chunk, y1 + 1), x0:x1 + 1]
        xs, ys = xs.ravel(), ys.ravel()
        src, ws = project(Hinv, np.column_stack([xs, ys]).astype(np.float64))
        ok = ws > 0
        yield xs, ys, src[:, 0], src[:, 1], ok


def sample(img, x, y, method):
    h, w = img.shape[:2]
    if method == "nearest":
        rx, ry = np.rint(np.nan_to_num(x, nan=-1)).astype(int), np.rint(np.nan_to_num(y, nan=-1)).astype(int)
        valid = (rx >= 0) & (rx < w) & (ry >= 0) & (ry < h)
        return img[np.clip(ry, 0, h - 1), np.clip(rx, 0, w - 1)], valid
    x = np.nan_to_num(x, nan=-1.0)
    y = np.nan_to_num(y, nan=-1.0)
    valid = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    xc = np.clip(x, 0, w - 1.000001)
    yc = np.clip(y, 0, h - 1.000001)
    x0, y0 = np.floor(xc).astype(int), np.floor(yc).astype(int)
    ax, ay = (xc - x0)[:, None], (yc - y0)[:, None]
    v = (img[y0, x0] * (1 - ax) * (1 - ay) + img[y0, x0 + 1] * ax * (1 - ay)
         + img[y0 + 1, x0] * (1 - ax) * ay + img[y0 + 1, x0 + 1] * ax * ay)
    return v, valid


def footprint_mask(H, shape, canvas_shape):
    h, w = shape[:2]
    mask = np.zeros(canvas_shape, bool)
    for xs, ys, sx, sy, ok in inverse_map_chunks(H, shape, canvas_shape):
        inside = ok & (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
        mask[ys[inside], xs[inside]] = True
    return mask


def inverse_warp(img, H, canvas_shape, method="bilinear"):
    img = img.reshape(img.shape[0], img.shape[1], -1).astype(np.float32)
    out = np.zeros(canvas_shape + (img.shape[2],), np.float32)
    mask = np.zeros(canvas_shape, bool)
    for xs, ys, sx, sy, ok in inverse_map_chunks(H, img.shape, canvas_shape):
        vals, valid = sample(img, sx, sy, method)
        valid &= ok
        out[ys[valid], xs[valid]] = vals[valid]
        mask[ys[valid], xs[valid]] = True
    return out, mask


def forward_warp(img, H, canvas_shape, method="nearest"):
    img = img.reshape(img.shape[0], img.shape[1], -1).astype(np.float32)
    h, w, C = img.shape
    Hc, Wc = canvas_shape
    ys, xs = np.mgrid[0:h, 0:w]
    dst, wd = project(H, np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64))
    keep = wd > 0
    dst, vals = dst[keep], img.reshape(-1, C)[keep]
    if method == "nearest":
        rx, ry = np.rint(dst[:, 0]).astype(int), np.rint(dst[:, 1]).astype(int)
        valid = (rx >= 0) & (rx < Wc) & (ry >= 0) & (ry < Hc)
        out = np.zeros((Hc, Wc, C), np.float32)
        mask = np.zeros(canvas_shape, bool)
        out[ry[valid], rx[valid]] = vals[valid]
        mask[ry[valid], rx[valid]] = True
        return out, mask
    x0, y0 = np.floor(dst[:, 0]).astype(int), np.floor(dst[:, 1]).astype(int)
    ax, ay = dst[:, 0] - x0, dst[:, 1] - y0
    acc = np.zeros((Hc * Wc, C), np.float64)
    wsum = np.zeros(Hc * Wc)
    for dx, dy, wt in ((0, 0, (1 - ax) * (1 - ay)), (1, 0, ax * (1 - ay)), (0, 1, (1 - ax) * ay), (1, 1, ax * ay)):
        px, py = x0 + dx, y0 + dy
        valid = (px >= 0) & (px < Wc) & (py >= 0) & (py < Hc)
        idx = py[valid] * Wc + px[valid]
        wsum += np.bincount(idx, wt[valid], Hc * Wc)
        for c in range(C):
            acc[:, c] += np.bincount(idx, wt[valid] * vals[valid, c], Hc * Wc)
    mask = wsum > 1e-8
    out = np.zeros((Hc * Wc, C), np.float32)
    out[mask] = acc[mask] / wsum[mask, None]
    return out.reshape(Hc, Wc, C), mask.reshape(Hc, Wc)


def blend_alpha(m1, m2, band=None):
    ov = m1 & m2
    Hc, Wc = m1.shape
    X = np.arange(Wc, dtype=np.float32)[None, :]
    has = ov.any(axis=1)
    xl = np.where(ov, X, np.float32(np.inf)).min(axis=1)
    xr = np.where(ov, X, np.float32(-np.inf)).max(axis=1)
    xl[~has], xr[~has] = 0.0, 0.0
    cols = np.arange(Wc)
    c1 = (m1.sum(axis=0) * cols).sum() / max(m1.sum(), 1)
    c2 = (m2.sum(axis=0) * cols).sum() / max(m2.sum(), 1)
    first_is_left = c1 <= c2
    pos = X if first_is_left else (Wc - 1 - X)
    if not first_is_left:
        xl, xr = Wc - 1 - xr, Wc - 1 - xl
    xl, xr = xl[:, None], xr[:, None]
    if band is None:
        a = np.where(xr > xl, (xr - pos) / np.maximum(xr - xl, 1e-6), 0.5)
    else:
        xm = (xl + xr) / 2.0
        a = (pos < xm).astype(np.float32) if band == 0 else (xm - pos) / band + 0.5
    return np.clip(a, 0.0, 1.0).astype(np.float32), ov


def blend_pair(I1, m1, I2, m2, band=None):
    a, ov = blend_alpha(m1, m2, band)
    out = np.where(m1[..., None], I1, I2)
    out[ov] = a[ov][:, None] * I1[ov] + (1 - a[ov][:, None]) * I2[ov]
    out[~(m1 | m2)] = 0
    return out, m1 | m2


def stitch(images, Hs, ref, warp="inverse", interp="bilinear", band=None, limit=1.5):
    Hc_list, canvas_shape, cinfo = canvas_from_homographies(Hs, [im.shape for im in images], images[ref].shape, limit)
    pano, pmask, holes = None, None, []
    for img, H in zip(images, Hc_list):
        if warp == "inverse":
            w, m = inverse_warp(img, H, canvas_shape, interp)
        else:
            w, m = forward_warp(img, H, canvas_shape, interp)
        holes.append(int((footprint_mask(H, img.shape, canvas_shape) & ~m).sum()))
        if pano is None:
            pano, pmask = w, m
        else:
            pano, pmask = blend_pair(pano, pmask, w, m, band)
    return pano, pmask, {"canvas": canvas_shape, "holes": holes, "H_canvas": Hc_list, **cinfo}
