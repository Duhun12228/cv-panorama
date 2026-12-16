import numpy as np

from .imgproc import gaussian_blur, gradient, max_filter


def harris_response(gray, sigma_d=1.0, sigma_i=2.0, k=0.05):
    L = gaussian_blur(gray, sigma_d)
    ix, iy = gradient(L)
    sxx = gaussian_blur(ix * ix, sigma_i)
    syy = gaussian_blur(iy * iy, sigma_i)
    sxy = gaussian_blur(ix * iy, sigma_i)
    det = sxx * syy - sxy * sxy
    tr = sxx + syy
    return det - k * tr * tr


def harris_detect(gray, sigma_d=1.0, sigma_i=2.0, k=0.05, rel_thresh=0.001,
                  nms_radius=3, border=16, max_kp=2000, kp_sigma=1.6):
    R = harris_response(gray, sigma_d, sigma_i, k)
    is_max = R == max_filter(R, nms_radius)
    mask = is_max & (R > rel_thresh * R.max())
    if border > 0:
        mask[:border, :] = mask[-border:, :] = False
        mask[:, :border] = mask[:, -border:] = False
    ys, xs = np.nonzero(mask)
    resp = R[ys, xs]
    order = np.argsort(-resp)[:max_kp]
    kps = np.column_stack([xs[order], ys[order], np.full(len(order), kp_sigma)]).astype(np.float64)
    return kps, resp[order]


if __name__ == "__main__":
    import argparse, os, time
    import cv2
    from .imgproc import load_gray

    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default="results/harris_check")
    a = ap.parse_args()

    gray = load_gray(a.image)
    t = time.time()
    kps, resp = harris_detect(gray)
    print(f"{a.image}: {len(kps)} corners in {time.time() - t:.2f} s")

    vis = cv2.imread(a.image)
    for x, y, _ in kps:
        cv2.circle(vis, (int(x), int(y)), 4, (0, 0, 255), 1)
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, "harris_" + os.path.basename(a.image).rsplit(".", 1)[0] + ".png")
    cv2.imwrite(out, vis)
    print("saved", out)
