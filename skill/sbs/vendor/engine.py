"""Measure objects in 3D SBS video, using the same geometry as the photo pipeline.

A video is not a photo with extra steps. Three things differ, and each one bit this project:

  * frames blur. A fast pan drops the Laplacian variance under 5 and SIFT returns zero
    correspondences; the relaxed retry in beampro_stereo recovers 0 -> 226.
  * SGBM gives up. On 1920x1080 frames of a plain desk it passes left-right consistency on 11-14%
    of pixels and returns a near-constant disparity no matter where the camera goes.
  * the scale differs. Three frames of a known 124.9 mm mouse measured 10.2 / 11.5 / 10.1 cm --
    consistently 15% small, while the ratio l/d stayed consistent across frames. The geometry is
    self-consistent; the baseline is not the photo baseline.

So a video needs: blur filtering, a per-mode baseline, tracking so one box survives many frames,
and a report that keeps the per-frame numbers visible instead of averaging them into a single lie.

    python tools/measure_video.py data/mouse/raw.mp4 \
        --box "583,181,1576,686:鼠标" --frames 20,140,540 --out out/video.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# Measured against a Logitech MX Master 3 in three frames of data/mouse: the video baseline is
# consistently smaller than the photo baseline. Provisional until a controlled calibration.
BASELINES = {"photo": 50.0, "video": 42.4}


def log(m):
    print(m, flush=True)


def track_box(gray_prev, gray_cur, box):
    """Carry a box from one frame to the next, including its scale.

    Translating the box by the median flow is not enough: as the camera closes in the object grows
    and a fixed-size box measures it smaller and smaller (12.3 -> 9.8 cm across one mouse clip).
    A partial affine fitted to the tracked points carries scale and rotation too.
    """
    import cv2
    x0, y0, x1, y1 = [int(v) for v in box]
    mask = np.zeros_like(gray_prev)
    mask[max(0, y0):y1, max(0, x0):x1] = 255
    pts = cv2.goodFeaturesToTrack(gray_prev, maxCorners=300, qualityLevel=0.01,
                                  minDistance=4, mask=mask)
    if pts is None or len(pts) < 8:
        return None
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(gray_prev, gray_cur, pts, None,
                                          winSize=(21, 21), maxLevel=3)
    good = (st.reshape(-1) == 1)
    if good.sum() < 6:
        return None
    M, _ = cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.LMEDS)
    if M is None:
        return None
    corners = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
    moved = cv2.transform(corners, M).reshape(-1, 2)
    return [float(moved[:, 0].min()), float(moved[:, 1].min()),
            float(moved[:, 0].max()), float(moved[:, 1].max())]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--box", required=True, help="x0,y0,x1,y1:name   (box on the first used frame)")
    ap.add_argument("--frames", default="", help="comma separated frame indices; default: 8 evenly")
    ap.add_argument("--times", default="", help="comma separated seconds; overrides --frames")
    ap.add_argument("--count", type=int, default=8, help="frames to sample when neither is given")
    ap.add_argument("--baseline-mm", type=float, default=None,
                    help="override; otherwise photo 50.0 / video 42.4 mm")
    ap.add_argument("--mode", choices=["auto", "flat", "tall"], default="flat")
    ap.add_argument("--polarity", choices=["auto", "dark", "bright"], default="auto")
    ap.add_argument("--width-line", choices=["centroid", "front", "back"], default="centroid",
                    help="front for objects that span depth (a laptop deck read 36.1 at centroid "
                         "and 32.8 at its front edge, against a true 32.06)")
    ap.add_argument("--scale-source", choices=["auto", "sgbm", "template"], default="template",
                    help="default template for video: SGBM collapsed to a constant 191 px on "
                         "1920x1080 frames while template matching tracked the camera correctly")
    ap.add_argument("--out", default="out/video_measure.json")
    ap.add_argument("--png", default="", help="write an annotated image of the measured box")
    ap.add_argument("--lang", choices=["zh", "en"], default="zh", help="annotation language")
    a = ap.parse_args()

    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import cv2
    import beampro_stereo as bs
    from stereo_measure import measure

    rng, _, nm = a.box.partition(":")
    box0 = [float(v) for v in rng.split(",")]
    name = nm.strip() or "物体"

    # a photo is a one-frame video; detecting that up front keeps a single entry point for both
    still = cv2.imread(str(a.video))
    if still is not None:
        cap = None
        W, H = still.shape[1], still.shape[0]
        nfr, fps = 1, 0.0
    else:
        cap = cv2.VideoCapture(a.video)
        if not cap.isOpened():
            log(f"cannot open {a.video}")
            return 1          # a missing file is an error, not a refusal
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0

    eye_w = W // 2
    per_eye_aspect = eye_w / H
    # 4:3 photos, 16:9 video; decided by the per-eye shape, not by the file extension
    kind = "photo" if abs(per_eye_aspect - 4 / 3) < abs(per_eye_aspect - 16 / 9) else "video"
    B = (a.baseline_mm if a.baseline_mm else BASELINES[kind]) / 1000.0
    log(f"[video] {a.video}  {W}x{H}  {nfr} frames @ {fps:.1f} fps  -> mode '{kind}'")
    log(f"[video] per-eye {eye_w}x{H} (aspect {per_eye_aspect:.2f}); baseline {B*1000:.1f} mm"
        + ("" if a.baseline_mm else "  (from the per-mode table, NOT calibrated per device)"))

    if a.times:
        idxs = [int(round(float(t) * fps)) for t in a.times.split(",")]
    elif a.frames:
        idxs = [int(v) for v in a.frames.split(",")]
    else:
        idxs = [int(round(x)) for x in np.linspace(0, max(nfr - 1, 0), a.count)]
    idxs = [i for i in idxs if 0 <= i < nfr]
    log(f"[video] frames {idxs}")

    import math

    rows, prev_gray, box = [], None, list(box0)
    for i in idxs:
        if cap is None:
            f, ok = still, True
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, f = cap.read()
        if not ok:
            continue
        L = f[:, :eye_w]
        R = f[:, eye_w:]
        gray = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY)
        sharp = bs.sharpness(gray)
        if prev_gray is not None:
            nb = track_box(prev_gray, gray, box)
            if nb is not None:
                box = nb
        prev_gray = gray

        # the intra-box split is 86 deg diagonal on the per-eye frame
        ar = eye_w / H
        hfov = 2 * math.atan(math.tan(math.radians(86) / 2) * (ar / math.hypot(ar, 1)))
        fpx = eye_w / (2 * math.tan(hfov / 2))

        try:
            Ll, gray_r, disp, conf, geo = bs.prepare_arrays(L, R, 192)
        except SystemExit as ex:
            rows.append(dict(frame=i, name=name, status=str(ex), sharpness=round(sharp, 1)))
            log(f"  f{i:5d}  对齐失败：{ex}（清晰度 {sharp:.1f}）")
            continue

        if not geo.get("ok", True):
            rows.append(dict(frame=i, name=name, status="pair misaligned: " + geo.get("reason", ""),
                             sharpness=round(sharp, 1), lrc_pct=round(geo.get("disparity_valid",0)*100,0)))
            log(f"  f{i:5d}  拒绝：{geo.get('reason')}")
            continue
        r, _ = measure(Ll, Ll, disp, conf, gray, gray_r,
                       [int(v) for v in box], name, B, fpx,
                       mode=a.mode, polarity=a.polarity,
                       scale_source=a.scale_source, width_line=a.width_line)
        r["frame"] = i
        r["time_s"] = round(i / fps, 2) if fps else None
        r["sharpness"] = round(sharp, 1)
        r["lrc_pct"] = round(geo.get("disparity_valid", 0) * 100, 0)
        r["n_sift"] = geo.get("n_matches", 0)
        rows.append(r)
        if r.get("status") == "ok":
            ts = "-" if r.get("time_s") is None else f"{r['time_s']:.2f}"
            log(f"  f{i:5d} t={ts:>5s}s  宽 {r['width_cm']:6.1f} 高 {r['height_cm']:6.1f} cm"
                f"  d={r['disparity_px']:5.1f} ({r.get('scale_source','?')[:8]})"
                f"  重复 {r['repeatability_pct']:5.1f}%  清晰 {sharp:5.1f}"
                f"  LRC {r['lrc_pct']:.0f}%")
        else:
            log(f"  f{i:5d}  {r.get('status')}  清晰 {sharp:.1f}")

    good = [r for r in rows if r.get("status") == "ok"
            and r.get("repeatability_pct") is not None
            and r["repeatability_pct"] <= 8.0]

    # Video has redundancy a photo lacks: if one frame's disparity disagrees with the rest by more
    # than a quarter, that frame's match is the odd one out. Frame 500 of the mouse clip measured
    # 22.1 cm this way while six neighbours said 9.8-12.8.
    if len(good) >= 3:
        dm = float(np.median([r["disparity_px"] for r in good]))
        kept = []
        for r in good:
            if abs(r["disparity_px"] - dm) / dm > 0.25:
                r["status"] = (f"outlier: d={r['disparity_px']:.0f} vs cross-frame median {dm:.0f}")
                log(f"  f{r['frame']:5d}  剔除：{r['status']}")
            else:
                kept.append(r)
        if len(kept) >= 2:
            good = kept
    summary = dict(video=str(a.video), mode=kind, baseline_mm=B * 1000,
                   object=name, n_frames=len(rows), n_usable=len(good))
    if good:
        w = np.array([r["width_cm"] for r in good])
        h = np.array([r["height_cm"] for r in good])
        d = np.array([r["disparity_px"] for r in good])
        summary.update(
            width_cm=round(float(np.median(w)), 1),
            height_cm=round(float(np.median(h)), 1),
            width_spread_pct=round(float((np.percentile(w, 75) - np.percentile(w, 25))
                                         / max(np.median(w), 1e-6) * 100), 1),
            width_min_cm=round(float(w.min()), 1), width_max_cm=round(float(w.max()), 1),
            disparity_median=round(float(np.median(d)), 1),
        )
        log(f"\n[summary] {len(good)}/{len(rows)} frames usable")
        log(f"[summary] 宽 中位 {summary['width_cm']} cm  (范围 {summary['width_min_cm']}"
            f"–{summary['width_max_cm']}, IQR/中位 {summary['width_spread_pct']}%)")
        log(f"[summary] 高 中位 {summary['height_cm']} cm")
    else:
        log("\n[summary] 没有可用帧 / no usable frame")

    if a.png and good:
        # the picture is the deliverable people actually read; render it in the requested language
        try:
            import cv2 as _cv
            from annotate_boxes import draw as _draw
            src = _cv.imread(str(a.video))
            if src is not None:
                frame_img = src[:, :src.shape[1] // 2]
            else:
                _c = _cv.VideoCapture(a.video)
                _c.set(_cv.CAP_PROP_POS_FRAMES, good[0]["frame"])
                _ok, _f = _c.read()
                _c.release()
                frame_img = _f[:, :_f.shape[1] // 2] if _ok else None
            if frame_img is not None:
                g0 = good[0]
                items = [dict(box=g0["box"], info=dict(
                    name=g0["name"], dims_cm=[g0["width_cm"], g0["height_cm"]],
                    height_cm=None, err_abs_cm=None,
                    err_pct=g0["repeatability_pct"], distance_m=g0.get("range_m"),
                    reliable=True, err_label="重复性",
                    note=f"d={g0['disparity_px']:.0f}px  LRC {g0.get('lrc_pct', 0):.0f}%"))]
                _draw(frame_img, items, a.png, scale_bar=False, lang=a.lang)
                log(f"[video] annotated -> {a.png}")
        except Exception as ex:
            log(f"[video] annotation skipped: {ex}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(summary=summary, rows=rows),
                                      ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"[video] -> {a.out}")
    return 0 if good else 2
