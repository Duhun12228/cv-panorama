import argparse
import json

import numpy as np
import cv2

from pipeline.panorama import frame_paths

COLORS = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0)]
ZOOM_R = 20
ZOOM_F = 8


def load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def draw_mark(img, x, y, color, label):
    p = (int(round(x)), int(round(y)))
    cv2.drawMarker(img, p, color, cv2.MARKER_CROSS, 16, 1)
    cv2.putText(img, label, (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def mark_pair(img_a, img_b, n, scale, title):
    w = img_a.shape[1]
    canvas = np.hstack([img_a, img_b])
    st = {"pts": [], "pending": None, "mouse": (w / 2, img_a.shape[0] / 2), "zc": (0, 0)}

    def click(X, Y):
        if st["pending"] is None:
            if X < w and len(st["pts"]) < n:
                st["pending"] = (X, Y)
        elif X >= w:
            px, py = st["pending"]
            st["pts"].append([round(px, 1), round(py, 1), round(X - w, 1), round(Y, 1)])
            st["pending"] = None

    def on_main(ev, x, y, flags, param):
        st["mouse"] = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN:
            click(float(x), float(y))

    def on_zoom(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN:
            cx, cy = st["zc"]
            click(cx - ZOOM_R + (x + 0.5) / ZOOM_F - 0.5, cy - ZOOM_R + (y + 0.5) / ZOOM_F - 0.5)

    cv2.namedWindow("pair", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("pair", int(canvas.shape[1] * scale), int(canvas.shape[0] * scale))
    cv2.namedWindow("zoom", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("zoom", (2 * ZOOM_R + 1) * ZOOM_F // 2, (2 * ZOOM_R + 1) * ZOOM_F // 2)
    cv2.setMouseCallback("pair", on_main)
    cv2.setMouseCallback("zoom", on_zoom)
    while True:
        vis = canvas.copy()
        for k, (x1, y1, x2, y2) in enumerate(st["pts"]):
            c = COLORS[k % len(COLORS)]
            draw_mark(vis, x1, y1, c, str(k + 1))
            draw_mark(vis, x2 + w, y2, c, str(k + 1))
        if st["pending"] is not None:
            draw_mark(vis, *st["pending"], (255, 255, 255), "?")
        step = "click LEFT frame" if st["pending"] is None else "click same spot in RIGHT frame"
        if len(st["pts"]) == n:
            step = "done: press Enter/n to save, u to undo"
        cv2.putText(vis, f"{title}  {len(st['pts'])}/{n}  {step}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("pair", vis)

        cx, cy = int(round(st["mouse"][0])), int(round(st["mouse"][1]))
        st["zc"] = (cx, cy)
        pad = np.pad(vis, ((ZOOM_R, ZOOM_R), (ZOOM_R, ZOOM_R), (0, 0)))
        crop = pad[cy:cy + 2 * ZOOM_R + 1, cx:cx + 2 * ZOOM_R + 1]
        if crop.shape[0] == 2 * ZOOM_R + 1 and crop.shape[1] == 2 * ZOOM_R + 1:
            z = cv2.resize(crop, None, fx=ZOOM_F, fy=ZOOM_F, interpolation=cv2.INTER_NEAREST)
            m = ZOOM_R * ZOOM_F + ZOOM_F // 2
            cv2.line(z, (m, 0), (m, z.shape[0]), (0, 255, 255), 1)
            cv2.line(z, (0, m), (z.shape[1], m), (0, 255, 255), 1)
            cv2.imshow("zoom", z)

        key = cv2.waitKey(20) & 0xFF
        if key == ord("u"):
            if st["pending"] is not None:
                st["pending"] = None
            elif st["pts"]:
                st["pts"].pop()
        elif key in (13, ord("n")) and len(st["pts"]) == n:
            return st["pts"]
        elif key == ord("q"):
            return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="Set1_frames")
    ap.add_argument("--out", default="checkpoints.json")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--scale", type=float, default=0.35)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()

    paths = frame_paths(a.frames)
    data = load_json(a.out)
    for i in range(len(paths) - 1):
        name = f"{i}-{i + 1}"
        if name in data and len(data[name]) >= a.n and not a.redo:
            print(f"{name}: already marked, skipped (use --redo to mark again)")
            continue
        pts = mark_pair(cv2.imread(paths[i]), cv2.imread(paths[i + 1]), a.n, a.scale, name)
        if pts is None:
            print("quit")
            break
        data[name] = pts
        save_json(a.out, data)
        print(f"{name}: saved {len(pts)} points")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
