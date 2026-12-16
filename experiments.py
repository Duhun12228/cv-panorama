import csv
import json
import os

import numpy as np
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline.panorama import frame_paths, detect_and_describe, pairwise_homographies, resolve_ref
from pipeline.imgproc import load_gray
from pipeline.stitch import chain_homographies, stitch, footprint_mask, canvas_from_homographies, inverse_warp, blend_alpha, blend_pair
from pipeline.sift import sift_detect, sift_describe
from pipeline.matching import match_descriptors
from pipeline.homography import transfer_error, ransac_homography, iterations_needed, normalize_points, apply_h
from test_pairs import downscaled_copy, rotated_copy, correct_matches, FACTORS, ANGLES


def save_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def print_rows(rows):
    keys = list(rows[0].keys())
    print(" | ".join(keys))
    for r in rows:
        print(" | ".join(f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]) for k in keys))


def load_checkpoints(path="checkpoints.json"):
    with open(path, encoding="utf-8") as f:
        return {k: np.array(v, np.float64) for k, v in json.load(f).items()}


def read_gray_u8(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY)


def detect_match(gray_a, gray_b, detector, ratio):
    ka, da = detect_and_describe(gray_a.astype(np.float64) / 255.0, detector)
    kb, db = detect_and_describe(gray_b.astype(np.float64) / 255.0, detector)
    m, _ = match_descriptors(da, db, ratio)
    return ka[:, :2], kb[:, :2], m


def score(xa, xb, m, ok):
    return {"kps_a": len(xa), "kps_b": len(xb), "matches": len(m), "correct": int(ok.sum()),
            "precision": float(ok.mean()) if len(ok) else 0.0}


def match_and_score(gray_a, gray_b, detector, ratio, judge):
    xa, xb, m = detect_match(gray_a, gray_b, detector, ratio)
    return score(xa, xb, m, judge(xa, xb, m))


def reference_homography(results, seed=0):
    src = np.vstack([xa[m[:, 0]] for xa, xb, m in results])
    dst = np.vstack([xb[m[:, 1]] for xa, xb, m in results])
    H, _, _ = ransac_homography(src, dst, n_iter=500, thresh=3.0, seed=seed)
    return H


def run_E1a(frames="Set1_frames", out="results/E1a", ratio=0.75, test_frame=1, adj_tol=3.0):
    paths = frame_paths(frames)
    grays = [read_gray_u8(p) for p in paths]
    cps = load_checkpoints()
    rows, refs = [], []
    for i in range(len(grays) - 1):
        res = {det: detect_match(grays[i], grays[i + 1], det, ratio) for det in ("harris", "sift")}
        H = reference_homography(list(res.values()))
        c = cps[f"{i}-{i + 1}"]
        refs.append({"pair": f"{i}-{i + 1}", "ref_checkpoint_error_px": float(transfer_error(H, c[:, :2], c[:, 2:]).mean())})
        for det, (xa, xb, m) in res.items():
            ok = transfer_error(H, xa[m[:, 0]], xb[m[:, 1]]) < adj_tol if len(m) else np.zeros(0, bool)
            rows.append({"detector": det, "pair": f"adjacent {i}-{i + 1}", **score(xa, xb, m, ok)})
    for det in ("harris", "sift"):
        for f in FACTORS:
            small, T = downscaled_copy(grays[test_frame], f)
            r = match_and_score(grays[test_frame], small, det, ratio, lambda xa, xb, m, T=T: correct_matches(xa, xb, m, T))
            rows.append({"detector": det, "pair": f"downscaled {f}x", **r})
    rows.sort(key=lambda r: r["detector"])
    save_csv(os.path.join(out, "E1a.csv"), rows)
    save_csv(os.path.join(out, "E1a_reference.csv"), refs)
    print_rows(rows)
    print_rows(refs)

    pairs = [r["pair"] for r in rows if r["detector"] == "sift"]
    x = np.arange(len(pairs))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, key, title in ((axes[0], "correct", "correct matches"), (axes[1], "precision", "precision")):
        for k, (det, color) in enumerate((("harris", "#d95f02"), ("sift", "#1b9e77"))):
            vals = [r[key] for r in rows if r["detector"] == det]
            bars = ax.bar(x + (k - 0.5) * 0.38, vals, 0.38, label=det.upper() if det == "sift" else "Harris", color=color)
            ax.bar_label(bars, fmt="%.2f" if key == "precision" else "%d", fontsize=7)
        ax.set_xticks(x, [p.replace("adjacent ", "adj ").replace("downscaled ", "down ") for p in pairs], fontsize=8)
        ax.set_title(title)
        ax.axvline(len(grays) - 1.5, color="gray", lw=0.8, ls="--")
    axes[1].set_ylim(0, 1.1)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "E1a.png"), dpi=200)
    print("saved", os.path.join(out, "E1a.csv"), os.path.join(out, "E1a.png"))
    return rows


E1B_STEPS = [
    ("baseline", {}),
    ("+subpixel", {"subpixel": True}),
    ("+scale_window", {"scale_window": True}),
    ("+ori_interp", {"ori_interp": True}),
    ("+multi_ori", {"multi_ori": True}),
    ("+edge", {"edge": True}),
    ("+weight_trilinear", {"weight_trilinear": True}),
    ("+clip", {"clip": True}),
]


def sift_features(gray_u8, opts):
    g = gray_u8.astype(np.float64) / 255.0
    kps = sift_detect(g, opts=opts)[0]
    desc, ori, idx = sift_describe(g, kps, opts=opts)
    return kps[idx, :2], desc, ori


def e1b_tests(base):
    tests = []
    for f in FACTORS:
        img, T = downscaled_copy(base, f)
        tests.append((f"down {f}x", img, T))
    for a in ANGLES:
        img, T = rotated_copy(base, a)
        tests.append((f"rot {a}", img, T))
    return tests


def e1b_eval(base, tests, opts, ratio, diag=False):
    xa, da, oa = sift_features(base, opts)
    rows, diags = [], []
    for name, img, T in tests:
        xb, db, ob = sift_features(img, opts)
        m, _ = match_descriptors(da, db, ratio)
        ok = correct_matches(xa, xb, m, T) if len(m) else np.zeros(0, bool)
        rows.append({"test": name, **score(xa, xb, m, ok)})
        if diag and len(m):
            q = np.c_[xa[m[:, 0]], np.ones(len(m))] @ T.T
            q = q[:, :2] / q[:, 2:]
            err = np.linalg.norm(q - xb[m[:, 1]], axis=1)
            rot = np.arctan2(T[1, 0], T[0, 0])
            dth = np.angle(np.exp(1j * (ob[m[:, 1]] - oa[m[:, 0]] - rot)))
            near = err < 6
            diags.append({"test": name, "matches": len(m), "err<2": int((err < 2).sum()),
                          "2<=err<6": int(((err >= 2) & (err < 6)).sum()), "err>=6": int((err >= 6).sum()),
                          "median_err_near": float(np.median(err[near])) if near.any() else float("nan"),
                          "ori_err_deg_median_near": float(np.degrees(np.median(np.abs(dth[near])))) if near.any() else float("nan")})
    return rows, diags


def run_E1b(frames="Set1_frames", out="results/E1b", ratio=0.75, test_frame=1):
    base = read_gray_u8(frame_paths(frames)[test_frame])
    tests = e1b_tests(base)
    names = [t[0] for t in tests]
    cum_rows, opts = [], {}
    diag_rows = []
    for step, add in E1B_STEPS:
        opts = {**opts, **add}
        rows, diags = e1b_eval(base, tests, opts, ratio, diag=step in ("baseline", "+clip"))
        for d in diags:
            diag_rows.append({"config": step, **d})
        for r in rows:
            cum_rows.append({"config": step, **r})
        print(step, [(r["test"], r["correct"], round(r["precision"], 3)) for r in rows], flush=True)
    final = dict(opts)
    abl_rows = []
    for key in final:
        o = {**final, key: False}
        rows, _ = e1b_eval(base, tests, o, ratio)
        for r in rows:
            abl_rows.append({"config": f"final -{key}", **r})
        print("final -" + key, [(r["test"], r["correct"], round(r["precision"], 3)) for r in rows], flush=True)
    save_csv(os.path.join(out, "E1b.csv"), cum_rows)
    save_csv(os.path.join(out, "E1b_ablation.csv"), abl_rows)
    save_csv(os.path.join(out, "E1b_diagnostics.csv"), diag_rows)

    steps = [s for s, _ in E1B_STEPS]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]
    for ax, key, title in ((axes[0], "correct", "correct matches"), (axes[1], "precision", "precision")):
        for k, name in enumerate(names):
            vals = [next(r[key] for r in cum_rows if r["config"] == s and r["test"] == name) for s in steps]
            ax.plot(range(len(steps)), vals, marker="o", color=colors[k], label=name)
        ax.set_xticks(range(len(steps)), steps, rotation=30, ha="right", fontsize=8)
        ax.set_title(title + " (cumulative)")
        ax.grid(alpha=0.3)
    axes[1].set_ylim(0, 1.05)
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "E1b.png"), dpi=200)

    fig, ax = plt.subplots(figsize=(12, 3.6))
    cfgs = ["final"] + [r for r in dict.fromkeys(r["config"] for r in abl_rows)]
    final_rows = [r for r in cum_rows if r["config"] == steps[-1]]
    table = {"final": final_rows, **{c: [r for r in abl_rows if r["config"] == c] for c in cfgs[1:]}}
    w = 0.8 / len(cfgs)
    x = np.arange(len(names))
    for k, c in enumerate(cfgs):
        vals = [next(r["correct"] for r in table[c] if r["test"] == n) for n in names]
        ax.bar(x + (k - (len(cfgs) - 1) / 2) * w, vals, w, label=c, color="black" if c == "final" else plt.cm.tab10(k))
    ax.set_xticks(x, names)
    ax.set_title("ablation: correct matches (final vs. one improvement removed)")
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "E1b_ablation.png"), dpi=200)
    print("saved", out)
    return cum_rows, abl_rows


def run_E2(frames="Set1_frames", out="results/E2", ratios=(None, 0.6, 0.75, 0.9), n_iter=500, thresh=3.0, seed=0):
    grays = [read_gray_u8(p).astype(np.float64) / 255.0 for p in frame_paths(frames)]
    feats = [detect_and_describe(g, "sift") for g in grays]
    cps = load_checkpoints()
    rows = []
    for i in range(len(grays) - 1):
        (ka, da), (kb, db) = feats[i], feats[i + 1]
        c = cps[f"{i}-{i + 1}"]
        for r in ratios:
            m, _ = match_descriptors(da, db, r)
            src, dst = ka[m[:, 0], :2], kb[m[:, 1], :2]
            H, inl, info = ransac_homography(src, dst, n_iter, thresh, seed=seed)
            w = info["inlier_ratio"]
            rows.append({"pair": f"{i}-{i + 1}", "ratio": "off" if r is None else r, "matches": len(m),
                         "inliers": int(info["n_inliers"]), "inlier_ratio": float(w),
                         "iterations_needed": float(iterations_needed(w)),
                         "checkpoint_err_px": float(transfer_error(H, c[:, :2], c[:, 2:]).mean())})
    save_csv(os.path.join(out, "E2.csv"), rows)
    print_rows(rows)

    labels = ["off" if r is None else str(r) for r in ratios]
    pairs = sorted({r["pair"] for r in rows})
    x = np.arange(len(labels))
    colors = ["#1b9e77", "#d95f02", "#7570b3"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, key, title in ((axes[0], "matches", "matches"), (axes[1], "inlier_ratio", "inlier ratio"),
                           (axes[2], "iterations_needed", "RANSAC iterations needed (p=0.99)")):
        for k, pr in enumerate(pairs):
            vals = [next(r[key] for r in rows if r["pair"] == pr and str(r["ratio"]) == l) for l in labels]
            ax.plot(x, vals, marker="o", color=colors[k], label=f"pair {pr}")
        ax.set_xticks(x, ["ratio " + l for l in labels])
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[1].set_ylim(0, 1.05)
    axes[2].set_yscale("log")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "E2.png"), dpi=200)
    print("saved", out)
    return rows


def dlt_condition(src, dst, normalize):
    if normalize:
        src, dst = apply_h(normalize_points(src), src), apply_h(normalize_points(dst), dst)
    x, y, u, v = src[:, 0], src[:, 1], dst[:, 0], dst[:, 1]
    z, o = np.zeros(len(x)), np.ones(len(x))
    A = np.vstack([np.column_stack([-x, -y, -o, z, z, z, u * x, u * y, u]),
                   np.column_stack([z, z, z, -x, -y, -o, v * x, v * y, v])])
    sv = np.linalg.svd(A, compute_uv=False)
    return float(sv[0] / sv[-2])


def run_E3(frames="Set1_frames", out="results/E3", ratio=0.75, n_iter=500, thresh=3.0, seeds=tuple(range(10))):
    grays = [read_gray_u8(p).astype(np.float64) / 255.0 for p in frame_paths(frames)]
    feats = [detect_and_describe(g, "sift") for g in grays]
    cps = load_checkpoints()
    configs = [("4-point", False, True), ("4-point", False, False), ("refit", True, True), ("refit", True, False)]
    raw, rows = [], []
    for i in range(len(grays) - 1):
        (ka, da), (kb, db) = feats[i], feats[i + 1]
        m, _ = match_descriptors(da, db, ratio)
        src, dst = ka[m[:, 0], :2], kb[m[:, 1], :2]
        c = cps[f"{i}-{i + 1}"]
        for model, refit, norm in configs:
            errs = []
            _, inl0, _ = ransac_homography(src, dst, n_iter, thresh, normalize=norm, refit=False, seed=seeds[0])
            cond = dlt_condition(src[inl0], dst[inl0], norm)
            for sd in seeds:
                H, inl, info = ransac_homography(src, dst, n_iter, thresh, normalize=norm, refit=refit, seed=sd)
                e = transfer_error(H, c[:, :2], c[:, 2:])
                errs.append(e.mean())
                raw.append({"pair": f"{i}-{i + 1}", "model": model, "normalize": norm, "seed": sd,
                            "inliers": int(info["n_inliers"]), **{f"cp{k + 1}": float(v) for k, v in enumerate(e)},
                            "mean_err_px": float(e.mean())})
            rows.append({"pair": f"{i}-{i + 1}", "model": model, "normalize": norm,
                         "mean_err_px": float(np.mean(errs)), "std_err_px": float(np.std(errs)),
                         "seed0_err_px": float(errs[0]), "cond_A_inliers": cond})
    save_csv(os.path.join(out, "E3.csv"), rows)
    save_csv(os.path.join(out, "E3_runs.csv"), raw)
    print_rows(rows)

    pairs = sorted({r["pair"] for r in rows})
    x = np.arange(len(pairs))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    colors = ["#fdae6b", "#d95f02", "#9ecae1", "#3182bd"]
    for k, (model, refit, norm) in enumerate(configs):
        sel = [next(r for r in rows if r["pair"] == p and r["model"] == model and r["normalize"] == norm) for p in pairs]
        ax.bar(x + (k - 1.5) * 0.2, [r["mean_err_px"] for r in sel], 0.2, yerr=[r["std_err_px"] for r in sel],
               capsize=2, color=colors[k], label=f"{model}, norm {'on' if norm else 'off'}")
    ax.set_xticks(x, [f"pair {p}" for p in pairs])
    ax.set_ylabel("checkpoint error (px)")
    ax.set_title("reprojection error on hand-marked checkpoints (mean of 10 seeds)")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "E3.png"), dpi=200)
    print("saved", out)
    return rows


def run_E4(frames="Set1_frames", out="results/E4", ratio=0.75, iters=(20, 100, 500), taus=(1.0, 3.0, 10.0),
           seeds=tuple(range(10)), fail_px=20.0):
    grays = [read_gray_u8(p).astype(np.float64) / 255.0 for p in frame_paths(frames)]
    feats = [detect_and_describe(g, "sift") for g in grays]
    cps = load_checkpoints()
    raw, rows = [], []
    for i in range(len(grays) - 1):
        (ka, da), (kb, db) = feats[i], feats[i + 1]
        m, _ = match_descriptors(da, db, ratio)
        src, dst = ka[m[:, 0], :2], kb[m[:, 1], :2]
        c = cps[f"{i}-{i + 1}"]
        for n in iters:
            for t in taus:
                inls, errs = [], []
                for sd in seeds:
                    H, inl, info = ransac_homography(src, dst, n, t, seed=sd)
                    e = float(transfer_error(H, c[:, :2], c[:, 2:]).mean())
                    inls.append(info["n_inliers"])
                    errs.append(e)
                    raw.append({"pair": f"{i}-{i + 1}", "iters": n, "tau": t, "seed": sd,
                                "inliers": int(info["n_inliers"]), "checkpoint_err_px": e})
                inls, errs = np.array(inls, float), np.array(errs)
                rows.append({"pair": f"{i}-{i + 1}", "iters": n, "tau": t, "matches": len(m),
                             "inliers_mean": float(inls.mean()), "inliers_std": float(inls.std()),
                             "err_median_px": float(np.median(errs)), "err_std_px": float(errs.std()),
                             "fails": int((errs > fail_px).sum())})
    save_csv(os.path.join(out, "E4.csv"), rows)
    save_csv(os.path.join(out, "E4_runs.csv"), raw)
    print_rows(rows)

    pairs = sorted({r["pair"] for r in rows})
    fig, axes = plt.subplots(2, len(pairs), figsize=(12, 5.6))
    colors = {1.0: "#1b9e77", 3.0: "#d95f02", 10.0: "#7570b3"}
    for j, pr in enumerate(pairs):
        for t in taus:
            sel = [next(r for r in rows if r["pair"] == pr and r["iters"] == n and r["tau"] == t) for n in iters]
            axes[0, j].errorbar(range(len(iters)), [r["inliers_mean"] for r in sel], yerr=[r["inliers_std"] for r in sel],
                                marker="o", capsize=3, color=colors[t], label=f"tau={t:g}")
            pts = [[r["checkpoint_err_px"] for r in raw if r["pair"] == pr and r["iters"] == n and r["tau"] == t] for n in iters]
            for k, ys in enumerate(pts):
                axes[1, j].scatter(np.full(len(ys), k + (t - 3.0) * 0.025), np.minimum(ys, 60), s=10, color=colors[t], alpha=0.7)
        for a in (axes[0, j], axes[1, j]):
            a.set_xticks(range(len(iters)), [f"{n} iters" for n in iters])
            a.grid(alpha=0.3)
        axes[0, j].set_title(f"pair {pr}: inliers (mean ± std, 10 runs)")
        axes[1, j].set_title(f"pair {pr}: checkpoint error per run (clipped 60)")
        axes[1, j].set_ylim(0, 62)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "E4.png"), dpi=200)
    print("saved", out)
    return rows


def warp_frames(frames, ref="middle", seed=0):
    paths = frame_paths(frames)
    colors = [cv2.imread(p).astype(np.float32) for p in paths]
    H_pairs, _, _ = pairwise_homographies([load_gray(p) for p in paths], seed=seed)
    r = resolve_ref(ref, len(paths))
    return colors, chain_homographies(H_pairs, r), r


def run_E5(frames="Set1_frames", out="results/E5", ref="middle", crop=160):
    import time
    colors, Hs, r = warp_frames(frames, ref)
    combos = [("forward", "nearest"), ("forward", "bilinear"), ("inverse", "nearest"), ("inverse", "bilinear")]
    rows, panos = [], {}
    for warp, interp in combos:
        t0 = time.time()
        pano, mask, info = stitch(colors, Hs, r, warp, interp)
        dt = time.time() - t0
        fp = np.zeros(info["canvas"], bool)
        areas = []
        for img, H in zip(colors, info["H_canvas"]):
            f = footprint_mask(H, img.shape, info["canvas"])
            areas.append(int(f.sum()))
            fp |= f
        hole_map = fp & ~mask
        rows.append({"warp": warp, "interp": interp,
                     **{f"holes_frame{k}": h for k, h in enumerate(info["holes"])},
                     **{f"holes_pct_frame{k}": round(100.0 * h / a, 2) for k, (h, a) in enumerate(zip(info["holes"], areas))},
                     "holes_panorama": int(hole_map.sum()), "holes_pct_panorama": round(100.0 * hole_map.sum() / fp.sum(), 2),
                     "seconds": round(dt, 1)})
        panos[(warp, interp)] = (pano, hole_map)
        os.makedirs(out, exist_ok=True)
        cv2.imwrite(os.path.join(out, f"E5_{warp}_{interp}.jpg"), np.clip(pano, 0, 255).astype(np.uint8))
        print(warp, interp, info["holes"], int(hole_map.sum()), f"{dt:.1f}s", flush=True)
    save_csv(os.path.join(out, "E5.csv"), rows)
    print_rows(rows)

    hm = panos[("forward", "nearest")][1]
    ys, xs = np.nonzero(hm)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    Hc, Wc = hm.shape
    y0, x0 = min(max(cy - crop // 2, 0), Hc - crop), min(max(cx - crop // 2, 0), Wc - crop)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, (warp, interp), row in zip(axes, combos, rows):
        pano, hmap = panos[(warp, interp)]
        img = np.clip(pano[y0:y0 + crop, x0:x0 + crop], 0, 255).astype(np.uint8)[..., ::-1].copy()
        img[hmap[y0:y0 + crop, x0:x0 + crop]] = (255, 0, 0)
        ax.imshow(img, interpolation="nearest")
        ax.set_title(f"{warp} + {interp}\nholes {row['holes_pct_panorama']}%", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"crop {crop}x{crop} px of frame 3 region; red = hole inside a frame footprint", fontsize=9, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(out, "E5.png"), dpi=200)
    print("saved", out)
    return rows


def to_gray(img):
    return img[..., 0] * 0.114 + img[..., 1] * 0.587 + img[..., 2] * 0.299


def run_E6(frames="Set1_frames", out="results/E6", ref="middle", bands=(0, 10, 50, 200, None),
           ghost_diff=25.0, crop=(220, 160)):
    colors, Hs, r = warp_frames(frames, ref)
    Hc_list, canvas, _ = canvas_from_homographies(Hs, [c.shape for c in colors], colors[r].shape)
    warped = [inverse_warp(c, H, canvas, "bilinear") for c, H in zip(colors, Hc_list)]
    rows, panos, seams = [], {}, []
    for band in bands:
        name = "whole" if band is None else str(band)
        pano, pm = warped[0]
        steps, ghost_total, seam_total, nrows_total = [], 0, 0.0, 0
        for k, (w, m) in enumerate(warped[1:], start=1):
            a, ov = blend_alpha(pm, m, band)
            g1, g2 = to_gray(pano), to_gray(w)
            diff = np.abs(g1 - g2)
            mixed = ov & (a > 0.05) & (a < 0.95)
            ghost = int((mixed & (diff > ghost_diff)).sum())
            out_, outm = blend_pair(pano, pm, w, m, band)
            go = to_gray(out_)
            ys = np.nonzero(ov.any(axis=1))[0]
            X = np.arange(ov.shape[1])
            xl = np.where(ov[ys], X, 10 ** 9).min(axis=1)
            xr = np.where(ov[ys], X, -1).max(axis=1)
            xm = ((xl + xr) // 2).astype(int)
            ok = (xm - 2 >= xl) & (xm + 2 <= xr)
            yy, xx = ys[ok], xm[ok]
            st = lambda g: np.abs(g[yy, xx + 2] - g[yy, xx - 2])
            step = np.maximum(st(go) - np.maximum(st(g1), st(g2)), 0)
            if band == bands[0]:
                seams.append((ys[ok], xm[ok], diff, ov))
            ghost_total += ghost
            seam_total += float(step.sum())
            nrows_total += int(ok.sum())
            steps.append({"band": name, "seam": f"{k - 1}+{k}", "overlap_px": int(ov.sum()), "mixed_px": int(mixed.sum()),
                          "ghost_px": ghost, "seam_excess_mean": float(step.mean()) if len(step) else 0.0})
            pano, pm = out_, outm
        rows.extend(steps)
        rows.append({"band": name, "seam": "all", "overlap_px": sum(s["overlap_px"] for s in steps),
                     "mixed_px": sum(s["mixed_px"] for s in steps), "ghost_px": ghost_total,
                     "seam_excess_mean": seam_total / max(nrows_total, 1)})
        panos[name] = pano
        os.makedirs(out, exist_ok=True)
        cv2.imwrite(os.path.join(out, f"E6_band_{name}.jpg"), np.clip(pano, 0, 255).astype(np.uint8))
        print(name, [(s["seam"], s["ghost_px"], round(s["seam_excess_mean"], 2)) for s in steps], flush=True)
    save_csv(os.path.join(out, "E6.csv"), rows)
    print_rows(rows)

    best = None
    for ys, xm, diff, ov in seams:
        sc = np.array([diff[y, x] for y, x in zip(ys, xm)])
        j = int(np.argmax(np.convolve(sc, np.ones(crop[1]), "same")))
        if best is None or sc[max(j - crop[1] // 2, 0): j + crop[1] // 2].mean() > best[0]:
            best = (sc[max(j - crop[1] // 2, 0): j + crop[1] // 2].mean(), ys[j], xm[j])
    _, cy, cx = best
    cw, ch = crop
    Hc, Wc = canvas
    y0, x0 = int(min(max(cy - ch // 2, 0), Hc - ch)), int(min(max(cx - cw // 2, 0), Wc - cw))
    names = list(panos)
    fig, axes = plt.subplots(1, len(names), figsize=(13, 2.9))
    for ax, n in zip(axes, names):
        tot = next(r for r in rows if r["band"] == n and r["seam"] == "all")
        ax.imshow(np.clip(panos[n][y0:y0 + ch, x0:x0 + cw], 0, 255).astype(np.uint8)[..., ::-1])
        ax.axvline(cx - x0, color="yellow", lw=0.6, ls="--")
        ax.set_title(f"band {n}\nghost px {tot['ghost_px']:,}, seam excess {tot['seam_excess_mean']:.2f}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "E6.png"), dpi=200)
    print("saved", out, "crop", x0, y0)
    return rows


def src_frames(folder):
    with open(os.path.join(folder, "summary.json"), encoding="utf-8") as f:
        return [s["src_frame"] for s in json.load(f)["saved"]]


def match_pair(fa, fb, ratio=0.75, n_iter=500, thresh=3.0, seed=0):
    (ka, da), (kb, db) = fa, fb
    m, _ = match_descriptors(da, db, ratio)
    return ransac_homography(ka[m[:, 0], :2], kb[m[:, 1], :2], n_iter, thresh, seed=seed)


def grid_points(shape, nx=16, ny=9, margin=20):
    h, w = shape[:2]
    gx, gy = np.meshgrid(np.linspace(margin, w - 1 - margin, nx), np.linspace(margin, h - 1 - margin, ny))
    return np.column_stack([gx.ravel(), gy.ravel()])


def drift(H_chain, H_direct, shape):
    from pipeline.stitch import project
    pts = grid_points(shape)
    pc, wc = project(H_chain, pts)
    pd, wd = project(H_direct, pts)
    h, w = shape[:2]
    inside = (wd > 0) & (wc > 0) & (pd[:, 0] >= 0) & (pd[:, 0] < w) & (pd[:, 1] >= 0) & (pd[:, 1] < h)
    d = np.linalg.norm(pc - pd, axis=1)[inside]
    return (float(d.mean()), float(d.max()), int(inside.sum())) if len(d) else (float("nan"), float("nan"), 0)


def e7_chain(args):
    n, cache = args
    if os.path.exists(cache):
        z = np.load(cache)
        return n, list(z["H"]), z["srcs"].tolist(), z["matches"].tolist(), z["inliers"].tolist()
    folder = f"Set1_every{n}"
    srcs, paths = src_frames(folder), frame_paths(folder)
    Hs, matches, inls = [], [], []
    prev = detect_and_describe(load_gray(paths[0]), "sift")
    for k in range(1, len(paths)):
        cur = detect_and_describe(load_gray(paths[k]), "sift")
        H, _, info = match_pair(prev, cur)
        Hs.append(H)
        matches.append(info["n_matches"])
        inls.append(info["n_inliers"])
        prev = cur
    np.savez(cache, H=np.array(Hs), srcs=np.array(srcs), matches=np.array(matches), inliers=np.array(inls))
    return n, Hs, srcs, matches, inls


def run_E7(out="results/E7", intervals=(5, 15, 30, 60), ref_src=540, ends=((0, 270), (1080, 810)), direct_iters=5000):
    from multiprocessing import Pool
    os.makedirs(out, exist_ok=True)
    jobs = [(n, os.path.join(out, f"H_every{n}.npz")) for n in intervals]
    with Pool(len(jobs)) as pool:
        chains = {n: (Hs, srcs, mt, il) for n, Hs, srcs, mt, il in pool.map(e7_chain, jobs)}
    base = "Set1_every30"
    P = dict(zip(src_frames(base), frame_paths(base)))
    need = {ref_src} | {e for e, _ in ends} | {m for _, m in ends}
    F = {s_: detect_and_describe(load_gray(P[s_]), "sift") for s_ in need}
    shape = cv2.imread(P[ref_src]).shape
    reference, ref_rows = {}, []
    for e, mid in ends:
        H1, _, i1 = match_pair(F[e], F[mid], n_iter=direct_iters)
        H2, _, i2 = match_pair(F[mid], F[ref_src], n_iter=direct_iters)
        reference[e] = H2 @ H1
        ref_rows.append({"end": e, "path": f"{e}->{mid}->{ref_src}", "inliers_hop1": i1["n_inliers"], "inliers_hop2": i2["n_inliers"]})
    rows, pair_rows = [], []
    for n in intervals:
        Hs, srcs, mt, il = chains[n]
        for k in range(len(Hs)):
            pair_rows.append({"interval": n, "pair": f"{srcs[k]}-{srcs[k + 1]}", "matches": int(mt[k]), "inliers": int(il[k]),
                              "inlier_ratio": float(il[k] / max(mt[k], 1))})
        M = chain_homographies(Hs, srcs.index(ref_src))
        row = {"interval": n, "frames": len(srcs), "pairs": len(Hs), "inliers_mean": float(np.mean(il)),
               "inliers_min": int(np.min(il)), "inlier_ratio_mean": float(np.mean(np.array(il) / np.maximum(mt, 1)))}
        for e, _ in ends:
            tag = "last" if e == max(x for x, _ in ends) else "first"
            mean_d, max_d, npts = drift(M[srcs.index(e)], reference[e], shape)
            row.update({f"err_{tag}_mean_px": mean_d, f"err_{tag}_max_px": max_d, f"err_{tag}_pts": npts})
        rows.append(row)
    save_csv(os.path.join(out, "E7.csv"), rows)
    save_csv(os.path.join(out, "E7_pairs.csv"), pair_rows)
    save_csv(os.path.join(out, "E7_reference.csv"), ref_rows)
    print_rows(ref_rows)
    print_rows(rows)

    colors = {5: "#1b9e77", 15: "#d95f02", 30: "#7570b3", 60: "#e7298a"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.6, 1]})
    for n in intervals:
        pr = [p for p in pair_rows if p["interval"] == n]
        x = [int(p["pair"].split("-")[1]) for p in pr]
        axes[0].plot(x, [p["inliers"] for p in pr], color=colors.get(n), lw=1, marker="o" if n >= 30 else None, ms=3,
                     label=f"every {n}")
    axes[0].set_xlabel("source frame index (end of pair)")
    axes[0].set_ylabel("inliers per pair")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    x = np.arange(len(intervals))
    for k, (tag, c, lab) in enumerate((("last", "#3182bd", "last frame (src 1080)"), ("first", "#9ecae1", "first frame (src 0)"))):
        vals = [r[f"err_{tag}_mean_px"] for r in rows]
        bb = axes[1].bar(x + (k - 0.5) * 0.38, vals, 0.38, color=c, label=lab)
        axes[1].bar_label(bb, fmt="%.1f", fontsize=7)
    axes[1].set_xticks(x, [f"every {n}" for n in intervals])
    axes[1].set_ylabel("accumulated error (px)")
    axes[1].set_title(f"chained H vs 2-hop reference, in ref frame src {ref_src}", fontsize=9)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "E7.png"), dpi=200)
    print("saved", out)
    return rows


def footprint_area(H, shape):
    from pipeline.stitch import project, frame_corners
    xy, w = project(H, frame_corners(shape))
    if np.any(w <= 0):
        return float("inf")
    x, y = xy[:, 0], xy[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def run_E8(frames="Set1_frames", out="results/E8", refs=(("first", 0), ("middle", 1), ("middle-2", 2)), limit=1.5):
    from pipeline.stitch import project, frame_corners
    paths = frame_paths(frames)
    colors = [cv2.imread(p).astype(np.float32) for p in paths]
    H_pairs, _, _ = pairwise_homographies([load_gray(p) for p in paths])
    h, w = colors[0].shape[:2]
    rows, panos = [], {}
    os.makedirs(out, exist_ok=True)
    for name, r in refs:
        Hs = chain_homographies(H_pairs, r)
        stretch = [footprint_area(H, c.shape) / (w * h) for H, c in zip(Hs, colors)]
        _, shape, cinfo = canvas_from_homographies(Hs, [c.shape for c in colors], colors[r].shape, limit)
        full = cinfo["canvas_full"]
        rows.append({"reference": name, "ref_frame": r, **{f"stretch_frame{k}": float(v) for k, v in enumerate(stretch)},
                     "canvas_full_h": full[0], "canvas_full_w": full[1],
                     "canvas_full_mpx": float(full[0] * full[1] / 1e6), "canvas_clipped_h": shape[0], "canvas_clipped_w": shape[1],
                     "clipped": cinfo["clipped"]})
        if name in ("first", "middle"):
            pano, mask, info = stitch(colors, Hs, r, limit=limit)
            ys, xs = np.nonzero(mask)
            crop = np.clip(pano[ys.min():ys.max() + 1, xs.min():xs.max() + 1], 0, 255).astype(np.uint8)
            outlines = []
            for H in info["H_canvas"]:
                xy, wv = project(H, frame_corners(colors[0].shape))
                outlines.append(None if np.any(wv <= 0) else xy - [xs.min(), ys.min()])
            panos[name] = (crop, outlines, r)
            cv2.imwrite(os.path.join(out, f"E8_{name}.jpg"), crop)
            del pano, mask
        print(rows[-1], flush=True)
    save_csv(os.path.join(out, "E8.csv"), rows)
    print_rows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [panos[k][0].shape[1] / panos[k][0].shape[0] for k in ("first", "middle")]})
    cols = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
    for ax, key in zip(axes, ("first", "middle")):
        crop, outlines, r = panos[key]
        row = next(x for x in rows if x["reference"] == key)
        ax.imshow(crop[..., ::-1])
        for k, o in enumerate(outlines):
            if o is not None:
                ax.add_patch(plt.Polygon(o, fill=False, ec=cols[k], lw=1.2))
        st = ", ".join("inf" if not np.isfinite(row[f"stretch_frame{k}"]) else f"{row[f'stretch_frame{k}']:.2f}" for k in range(len(colors)))
        ax.set_title(f"ref = {key} (frame {r}); area stretch [{st}]", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "E8.png"), dpi=200)
    print("saved", out)
    return rows


def run_E9(frames="Set2_frames", out="results/E9", compare="Set1_frames", thresh=3.0):
    os.makedirs(out, exist_ok=True)
    rows, pair_data = [], {}
    for name in (compare, frames):
        paths = frame_paths(name)
        grays = [load_gray(p) for p in paths]
        Hs, infos, _ = pairwise_homographies(grays)
        for H, info in zip(Hs, infos):
            err = transfer_error(H, info["src"], info["dst"])
            rows.append({"set": name, "pair": info["pair"], "matches": info["n_matches"], "inliers": info["n_inliers"],
                         "inlier_ratio": float(info["inlier_ratio"]), "median_err_px": float(np.median(err)),
                         "inlier_rms_px": float(np.sqrt(np.mean(err[info["inliers"]] ** 2)))})
            if name == frames:
                pair_data[info["pair"]] = (info["src"], info["dst"], err, info["inliers"])
    save_csv(os.path.join(out, "E9.csv"), rows)
    print_rows(rows)

    colors, Hs, r = warp_frames(frames)
    pano, mask, info = stitch(colors, Hs, r)
    ys, xs = np.nonzero(mask)
    crop = np.clip(pano[ys.min():ys.max() + 1, xs.min():xs.max() + 1], 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(out, "E9_panorama.jpg"), crop)
    del pano, mask

    s2 = [x for x in rows if x["set"] == frames]
    worst = min(s2, key=lambda x: x["inlier_ratio"])["pair"]
    src, dst, err, inl = pair_data[worst]
    a = int(worst.split("-")[0])
    img = cv2.imread(frame_paths(frames)[a])[..., ::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1, crop.shape[1] / crop.shape[0] * 720 / 1280 * 0.9]})
    axes[0].imshow(img)
    axes[0].scatter(src[~inl, 0], src[~inl, 1], s=8, c="#e7298a", label=f"outlier ({(~inl).sum()})")
    axes[0].scatter(src[inl, 0], src[inl, 1], s=8, c="#1b9e77", label=f"inlier ({inl.sum()})")
    axes[0].set_title(f"Set 2 pair {worst}: RANSAC inliers/outliers on frame {a}", fontsize=8)
    axes[0].legend(fontsize=7, loc="lower right")
    axes[0].axis("off")
    axes[1].imshow(crop[..., ::-1])
    axes[1].set_title("Set 2 panorama (ref = middle, whole-overlap blending)", fontsize=8)
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "E9.png"), dpi=200)
    print("saved", out, "worst", worst)
    return rows


EXPERIMENTS = {"E1a": run_E1a, "E1b": run_E1b, "E2": run_E2, "E3": run_E3, "E4": run_E4, "E5": run_E5, "E6": run_E6, "E7": run_E7, "E8": run_E8, "E9": run_E9}
