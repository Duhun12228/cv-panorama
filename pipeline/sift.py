import numpy as np

from .imgproc import gaussian_blur, gradient


def build_gaussian_pyramid(gray, n_octaves=4, s=3, sigma0=1.6, sigma_in=0.5, min_size=16):
    k = 2.0 ** (1.0 / s)
    sigmas = sigma0 * k ** np.arange(s + 3)
    base = gaussian_blur(gray, np.sqrt(max(sigma0 ** 2 - sigma_in ** 2, 0.01)))
    pyramid = []
    for o in range(n_octaves):
        if min(base.shape) < min_size:
            break
        levels = [base]
        for i in range(1, s + 3):
            levels.append(gaussian_blur(levels[-1], np.sqrt(sigmas[i] ** 2 - sigmas[i - 1] ** 2)))
        pyramid.append(np.stack(levels))
        base = levels[s][::2, ::2]
    return pyramid, sigmas


def build_dog(pyramid):
    return [g[1:] - g[:-1] for g in pyramid]


def find_extrema(dog, contrast_thresh):
    L, H, W = dog.shape
    c = dog[1:-1, 1:-1, 1:-1]
    nmax = np.full(c.shape, -np.inf)
    nmin = np.full(c.shape, np.inf)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == 0 and dy == 0 and dx == 0:
                    continue
                n = dog[1 + dz:L - 1 + dz, 1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx]
                nmax = np.maximum(nmax, n)
                nmin = np.minimum(nmin, n)
    mask = ((c > nmax) | (c < nmin)) & (np.abs(c) > contrast_thresh)
    z, y, x = np.nonzero(mask)
    return z + 1, y + 1, x + 1


BASE_OPTS = {"subpixel": False, "scale_window": False, "ori_interp": False, "multi_ori": False,
             "edge": False, "weight_trilinear": False, "clip": False}


def dog_derivatives(dog, z, y, x):
    c = dog[z, y, x]
    dx = (dog[z, y, x + 1] - dog[z, y, x - 1]) * 0.5
    dy = (dog[z, y + 1, x] - dog[z, y - 1, x]) * 0.5
    ds = (dog[z + 1, y, x] - dog[z - 1, y, x]) * 0.5
    dxx = dog[z, y, x + 1] + dog[z, y, x - 1] - 2 * c
    dyy = dog[z, y + 1, x] + dog[z, y - 1, x] - 2 * c
    dss = dog[z + 1, y, x] + dog[z - 1, y, x] - 2 * c
    dxy = (dog[z, y + 1, x + 1] - dog[z, y + 1, x - 1] - dog[z, y - 1, x + 1] + dog[z, y - 1, x - 1]) * 0.25
    dxs = (dog[z + 1, y, x + 1] - dog[z + 1, y, x - 1] - dog[z - 1, y, x + 1] + dog[z - 1, y, x - 1]) * 0.25
    dys = (dog[z + 1, y + 1, x] - dog[z + 1, y - 1, x] - dog[z - 1, y + 1, x] + dog[z - 1, y - 1, x]) * 0.25
    g = np.array([dx, dy, ds])
    Hm = np.array([[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]])
    return g, Hm


def refine_keypoints(dog, z, y, x, contrast_thresh, subpixel, edge_r, border, max_iter=5):
    L, H, W = dog.shape
    out = []
    for zi, yi, xi in zip(z.tolist(), y.tolist(), x.tolist()):
        off = np.zeros(3)
        val = dog[zi, yi, xi]
        if subpixel:
            ok = False
            for _ in range(max_iter):
                g, Hm = dog_derivatives(dog, zi, yi, xi)
                try:
                    off = -np.linalg.solve(Hm, g)
                except np.linalg.LinAlgError:
                    break
                if np.all(np.abs(off) < 0.5):
                    ok = True
                    break
                xi += int(np.round(off[0]))
                yi += int(np.round(off[1]))
                zi += int(np.round(off[2]))
                if not (1 <= zi <= L - 2 and border <= yi < H - border and border <= xi < W - border):
                    break
            if not ok:
                continue
            val = dog[zi, yi, xi] + 0.5 * g @ off
        if abs(val) <= contrast_thresh:
            continue
        if edge_r:
            _, Hm = dog_derivatives(dog, zi, yi, xi)
            tr = Hm[0, 0] + Hm[1, 1]
            det = Hm[0, 0] * Hm[1, 1] - Hm[0, 1] ** 2
            if det <= 0 or tr * tr * edge_r >= (edge_r + 1) ** 2 * det:
                continue
        out.append((xi + off[0], yi + off[1], zi + off[2], abs(val)))
    return np.array(out).reshape(-1, 4)


def sift_detect(gray, n_octaves=4, s=3, sigma0=1.6, contrast_thresh=0.01, border=5, max_kp=None, opts=None):
    o_ = {**BASE_OPTS, **(opts or {})}
    pyramid, sigmas = build_gaussian_pyramid(gray, n_octaves, s, sigma0)
    dogs = build_dog(pyramid)
    out, resp = [], []
    for o, dog in enumerate(dogs):
        refine = o_["subpixel"] or o_["edge"]
        z, y, x = find_extrema(dog, 0.5 * contrast_thresh if o_["subpixel"] else contrast_thresh)
        H, W = dog.shape[1:]
        keep = (x >= border) & (x < W - border) & (y >= border) & (y < H - border)
        z, y, x = z[keep], y[keep], x[keep]
        scale = 2.0 ** o
        if refine:
            r = refine_keypoints(dog, z, y, x, contrast_thresh, o_["subpixel"], 10.0 if o_["edge"] else None, border)
            out.append(np.column_stack([r[:, 0] * scale, r[:, 1] * scale, sigma0 * 2.0 ** (r[:, 2] / s) * scale]))
            resp.append(r[:, 3])
            continue
        out.append(np.column_stack([x * scale, y * scale, sigmas[z] * scale]))
        resp.append(np.abs(dog[z, y, x]))
    kps = np.vstack(out) if out else np.zeros((0, 3))
    resp = np.concatenate(resp) if resp else np.zeros(0)
    order = np.argsort(-resp)
    if max_kp is not None:
        order = order[:max_kp]
    return kps[order].astype(np.float64), resp[order]


def keypoint_levels(kps, s=3, sigma0=1.6, n_levels=None):
    t = np.log2(kps[:, 2] / sigma0)
    octave = np.maximum(np.floor(t - 1e-6), 0).astype(int)
    layer = np.clip(np.round((t - octave) * s), 0, s).astype(int)
    if n_levels is not None:
        octave = np.minimum(octave, n_levels - 1)
    return octave, layer


def bilinear(img, x, y):
    H, W = img.shape
    inside = (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
    xc = np.clip(x, 0, W - 1.000001)
    yc = np.clip(y, 0, H - 1.000001)
    x0 = np.floor(xc).astype(int)
    y0 = np.floor(yc).astype(int)
    ax = xc - x0
    ay = yc - y0
    v = (img[y0, x0] * (1 - ax) * (1 - ay) + img[y0, x0 + 1] * ax * (1 - ay)
         + img[y0 + 1, x0] * (1 - ax) * ay + img[y0 + 1, x0 + 1] * ax * ay)
    return np.where(inside, v, 0.0)


def dominant_orientation(ix, iy, px, py, sigma_level, n_bins=36, interp=False, multi=False):
    sw = 1.5 * sigma_level
    r = int(np.ceil(3 * sw))
    H, W = ix.shape
    d = np.arange(-r, r + 1)
    dy, dx = np.meshgrid(d, d, indexing="ij")
    dx, dy = dx.ravel(), dy.ravel()
    xs = np.rint(px)[:, None].astype(int) + dx[None, :]
    ys = np.rint(py)[:, None].astype(int) + dy[None, :]
    valid = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    xs = np.clip(xs, 0, W - 1)
    ys = np.clip(ys, 0, H - 1)
    gx, gy = ix[ys, xs], iy[ys, xs]
    mag = np.hypot(gx, gy) * np.exp(-(dx ** 2 + dy ** 2) / (2 * sw ** 2))[None, :] * valid
    ang = np.mod(np.arctan2(gy, gx), 2 * np.pi)
    b = np.minimum((ang / (2 * np.pi) * n_bins).astype(int), n_bins - 1)
    n = len(px)
    hist = np.bincount((np.arange(n)[:, None] * n_bins + b).ravel(), mag.ravel(), n * n_bins).reshape(n, n_bins)
    if interp:
        hist = (6 * hist + 4 * (np.roll(hist, 1, 1) + np.roll(hist, -1, 1))
                + np.roll(hist, 2, 1) + np.roll(hist, -2, 1)) / 16.0
    left, right = np.roll(hist, 1, 1), np.roll(hist, -1, 1)
    if multi:
        peak = (hist > left) & (hist > right) & (hist >= 0.8 * hist.max(axis=1, keepdims=True))
        peak[np.arange(n), np.argmax(hist, axis=1)] = True
        kp_idx, bins = np.nonzero(peak)
    else:
        kp_idx, bins = np.arange(n), np.argmax(hist, axis=1)
    shift = np.zeros(len(kp_idx))
    if interp:
        l_, c_, r_ = left[kp_idx, bins], hist[kp_idx, bins], right[kp_idx, bins]
        den = l_ - 2 * c_ + r_
        shift = np.where(np.abs(den) > 1e-12, 0.5 * (l_ - r_) / np.where(den == 0, 1, den), 0.0)
    return kp_idx, np.mod((bins + 0.5 + shift) * (2 * np.pi / n_bins), 2 * np.pi)


def window_descriptor(ix, iy, px, py, theta, spacing=None, weight_trilinear=False, clip=False,
                      width=16, n_cells=4, n_bins=8):
    off = np.arange(width) - (width - 1) / 2.0
    v, u = np.meshgrid(off, off, indexing="ij")
    u, v = u.ravel(), v.ravel()
    n = len(px)
    sp = np.ones(n) if spacing is None else spacing
    U, V = u[None, :] * sp[:, None], v[None, :] * sp[:, None]
    c, s_ = np.cos(theta)[:, None], np.sin(theta)[:, None]
    xs = px[:, None] + c * U - s_ * V
    ys = py[:, None] + s_ * U + c * V
    gx = bilinear(ix, xs, ys)
    gy = bilinear(iy, xs, ys)
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx) - theta[:, None], 2 * np.pi)
    cell_size = width // n_cells
    dim = n_cells * n_cells * n_bins
    rows = np.arange(n)[:, None] * dim
    if not weight_trilinear:
        ob = np.minimum((ang / (2 * np.pi) * n_bins).astype(int), n_bins - 1)
        cx = (np.arange(width) // cell_size)
        cell = (cx[:, None] * n_cells + cx[None, :]).ravel()
        desc = np.bincount((rows + cell[None, :] * n_bins + ob).ravel(), mag.ravel(), n * dim)
    else:
        mag = mag * np.exp(-(u ** 2 + v ** 2) / (2 * (width / 2.0) ** 2))[None, :]
        cxf = (u + width / 2.0) / cell_size - 0.5
        cyf = (v + width / 2.0) / cell_size - 0.5
        of = ang / (2 * np.pi) * n_bins
        x0, y0, o0 = np.floor(cxf).astype(int), np.floor(cyf).astype(int), np.floor(of).astype(int)
        fx, fy, fo = cxf - x0, cyf - y0, of - o0
        desc = np.zeros(n * dim)
        for dx in (0, 1):
            wx, cxi = (fx if dx else 1 - fx), x0 + dx
            for dy in (0, 1):
                wy, cyi = (fy if dy else 1 - fy), y0 + dy
                valid = (cxi >= 0) & (cxi < n_cells) & (cyi >= 0) & (cyi < n_cells)
                cell = (cyi * n_cells + cxi)[valid]
                for do in (0, 1):
                    wo, oi = (fo if do else 1 - fo), np.mod(o0 + do, n_bins)
                    wt = (mag * wo)[:, valid] * (wx * wy)[valid][None, :]
                    idx = rows + cell[None, :] * n_bins + oi[:, valid]
                    desc += np.bincount(idx.ravel(), wt.ravel(), n * dim)
    desc = desc.reshape(n, dim)
    desc = desc / np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), 1e-12)
    if clip:
        desc = np.minimum(desc, 0.2)
        desc = desc / np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), 1e-12)
    return desc


def sift_describe(gray, kps, n_octaves=4, s=3, sigma0=1.6, opts=None):
    o_ = {**BASE_OPTS, **(opts or {})}
    pyramid, sigmas = build_gaussian_pyramid(gray, n_octaves, s, sigma0)
    octave, layer = keypoint_levels(kps, s, sigma0, len(pyramid))
    descs, oris, idxs = [], [], []
    for o in np.unique(octave):
        for l in np.unique(layer[octave == o]):
            sel = np.nonzero((octave == o) & (layer == l))[0]
            ix, iy = gradient(pyramid[o][l])
            px = kps[sel, 0] / 2.0 ** o
            py = kps[sel, 1] / 2.0 ** o
            k_idx, theta = dominant_orientation(ix, iy, px, py, sigmas[l], interp=o_["ori_interp"], multi=o_["multi_ori"])
            spacing = kps[sel[k_idx], 2] / 2.0 ** o / sigma0 if o_["scale_window"] else None
            descs.append(window_descriptor(ix, iy, px[k_idx], py[k_idx], theta, spacing,
                                           o_["weight_trilinear"], o_["clip"]))
            oris.append(theta)
            idxs.append(sel[k_idx])
    if not descs:
        return np.zeros((0, 128)), np.zeros(0), np.zeros(0, int)
    return np.vstack(descs), np.concatenate(oris), np.concatenate(idxs)


if __name__ == "__main__":
    import argparse, os, time
    import cv2
    from .imgproc import load_gray

    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--thresh", type=float, default=0.01)
    ap.add_argument("--out", default="results/sift_check")
    a = ap.parse_args()

    gray = load_gray(a.image)
    t = time.time()
    kps, resp = sift_detect(gray, contrast_thresh=a.thresh)
    print(f"{a.image}: {len(kps)} key-points in {time.time() - t:.2f} s")
    octave = np.floor(np.log2(kps[:, 2] / 1.6) - 1e-6).astype(int)
    print("per octave:", np.bincount(octave))

    vis = cv2.imread(a.image)
    colors = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255)]
    for (x, y, sg), o in zip(kps, octave):
        cv2.circle(vis, (int(round(x)), int(round(y))), max(2, int(round(2 * sg))), colors[o % 4], 1)
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, "sift_" + os.path.basename(a.image).rsplit(".", 1)[0] + ".png")
    cv2.imwrite(out, vis)
    print("saved", out)
