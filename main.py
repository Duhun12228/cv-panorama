import argparse
import os
import time

import numpy as np
import cv2

from pipeline.panorama import build_panorama


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", default=None)
    p.add_argument("--frames", default="Set1_frames")
    p.add_argument("--detector", choices=["sift", "harris"], default="sift")
    p.add_argument("--ratio", type=float, default=0.75)
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--tau", type=float, default=3.0)
    p.add_argument("--ref", default="middle")
    p.add_argument("--warp", choices=["inverse", "forward"], default="inverse")
    p.add_argument("--interp", choices=["bilinear", "nearest"], default="bilinear")
    p.add_argument("--band", type=float, default=None)
    p.add_argument("--limit", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    return p.parse_args()


def main():
    a = parse_args()
    t = time.time()
    if a.exp:
        from experiments import EXPERIMENTS
        EXPERIMENTS[a.exp]()
        print(f"{a.exp} done ({time.time() - t:.1f} s)")
        return
    pano, mask, info = build_panorama(a.frames, a.detector, a.ratio, a.iters, a.tau, seed=a.seed,
                                      ref=a.ref, warp=a.warp, interp=a.interp, band=a.band, limit=a.limit)
    out = a.out or os.path.join("results", f"panorama_{os.path.basename(a.frames.rstrip('/'))}.jpg")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    ys, xs = np.nonzero(mask)
    pano = pano[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    cv2.imwrite(out, np.clip(pano, 0, 255).astype(np.uint8))
    for p in info["pairs"]:
        print(f"pair {p['pair']}: matches {p['n_matches']}, inliers {p['n_inliers']} ({p['inlier_ratio']:.2f})")
    fh, fw = info["canvas_full"]
    print(f"reference frame {info['ref']}, canvas {info['canvas'][1]}x{info['canvas'][0]} "
          f"(unclipped {fw:.0f}x{fh:.0f}, clipped={info['clipped']}), holes {info['holes']}")
    print(f"saved {out} ({time.time() - t:.1f} s)")


if __name__ == "__main__":
    main()
