import glob
import os

import numpy as np
import cv2

from .imgproc import load_gray
from .harris import harris_detect
from .sift import sift_detect, sift_describe
from .matching import match_descriptors
from .homography import ransac_homography
from .stitch import chain_homographies, stitch


def frame_paths(folder):
    return sorted(glob.glob(os.path.join(folder, "frame_*.jpg")) + glob.glob(os.path.join(folder, "frame_*.png")))


def detect_and_describe(gray, detector="sift", opts=None):
    kps = harris_detect(gray)[0] if detector == "harris" else sift_detect(gray, opts=opts)[0]
    desc, _, idx = sift_describe(gray, kps, opts=opts)
    return kps[idx], desc


def pairwise_homographies(grays, detector="sift", ratio=0.75, n_iter=500, thresh=3.0,
                          normalize=True, refit=True, seed=0):
    feats = [detect_and_describe(g, detector) for g in grays]
    Hs, infos = [], []
    for i in range(len(grays) - 1):
        (ka, da), (kb, db) = feats[i], feats[i + 1]
        m, _ = match_descriptors(da, db, ratio)
        src, dst = ka[m[:, 0], :2], kb[m[:, 1], :2]
        H, inl, info = ransac_homography(src, dst, n_iter, thresh, normalize, refit, seed)
        if H is None:
            raise RuntimeError(f"no homography for pair {i}-{i + 1}")
        info.update({"pair": f"{i}-{i + 1}", "src": src, "dst": dst, "inliers": inl})
        Hs.append(H)
        infos.append(info)
    return Hs, infos, feats


def resolve_ref(ref, n):
    if ref == "first":
        return 0
    if ref == "middle":
        return (n - 1) // 2
    return int(ref)


def build_panorama(folder, detector="sift", ratio=0.75, n_iter=500, thresh=3.0, normalize=True,
                   refit=True, seed=0, ref="middle", warp="inverse", interp="bilinear", band=None, limit=1.5):
    paths = frame_paths(folder)
    colors = [cv2.imread(p).astype(np.float32) for p in paths]
    grays = [load_gray(p) for p in paths]
    H_pairs, infos, _ = pairwise_homographies(grays, detector, ratio, n_iter, thresh, normalize, refit, seed)
    r = resolve_ref(ref, len(paths))
    Hs = chain_homographies(H_pairs, r)
    pano, mask, sinfo = stitch(colors, Hs, r, warp, interp, band, limit)
    return pano, mask, {"paths": paths, "ref": r, "pairs": infos, "H_to_ref": Hs, **sinfo}
