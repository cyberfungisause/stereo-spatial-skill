"""Object sizes from a Beam Pro stereo pair, using disparity -- the thing a single photo lacks.

The algebra. For a rectified pair:

    disparity at the object     d    = f * B / Z      (B = stereo baseline, Z = distance)
    the object's pixel extent   l_px = f * L / Z      (L = its real extent)

Divide the second by the first and the focal length cancels:

    L = B * (l_px / d)

Two consequences that matter:

  * the ratio l_px/d is measurable with NO calibration at all, so the unitless RELATIVE sizes of
    objects in a scene follow from the pair alone. A photograph cannot do this.
  * the moment one length in the scene is known -- a door, a keyboard, a tablet of known model --
    the baseline falls out, and every other object becomes metric. No focal length needed.

Rectification: `stereoRectifyUncalibrated` shrinks the horizontal scale (measured here: median
disparity 41 px -> 8 px), which throws away precision. Instead only the vertical shear that the
matcher actually suffers is removed, fitted from inlier correspondences, keeping the disparity
scale intact.

    python tools/beampro_stereo.py data/beampro/s1.bin --auto \
        --boxes "290,205,1060,700:显示器;1045,850,1470,1190:平板" \
        --reference "1045,850,1470,1190:平板:281" --out out/beampro/objects.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

def imread_unicode(path):
    """cv2.imread cannot open a non-ASCII path on Windows; imdecode can."""
    import cv2
    import numpy as np
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path, img):
    import cv2
    import numpy as np
    ext = str(path).rsplit(".", 1)[-1]
    ok, buf = cv2.imencode("." + ext, img)
    if ok:
        buf.tofile(str(path))
    return ok

ZH = {"monitor": "显示器", "keyboard": "键盘", "mouse": "鼠标", "tablet": "平板",
      "laptop": "笔记本", "backpack": "背包", "bottle": "水瓶", "chair": "椅子",
      "door": "门", "desk": "桌子"}


def log(m):
    print(m, flush=True)


def split_pair(path):
    import cv2
    img = imread_unicode(path)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    H, W = img.shape[:2]
    half = W // 2
    return img[:, :half], img[:, half:2 * half]


def sharpness(g):
    """Laplacian variance: a cheap blur detector. Video frames from a fast pan fall below ~5."""
    import cv2
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def correspondences(g1, g2, maxf=6000):
    """SIFT correspondences, with one relaxed retry.

    A single pass of default thresholds returns nothing on a blurred or low-texture pair -- video
    frames of a plain desk yielded 0 matches at defaults while the neighbouring sharp frames gave
    32. Relaxing the contrast threshold and the ratio test recovers those rather than failing the
    whole measurement.
    """
    import cv2
    for attempt, (ct, ratio, need) in enumerate(((0.04, 0.75, 30), (0.008, 0.88, 12))):
        sift = cv2.SIFT_create(maxf, contrastThreshold=ct, edgeThreshold=10)
        k1, d1 = sift.detectAndCompute(g1, None)
        k2, d2 = sift.detectAndCompute(g2, None)
        if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
            continue
        bf = cv2.BFMatcher()
        raw = [(a.queryIdx, a.trainIdx) for a, b in bf.knnMatch(d1, d2, k=2)
               if a.distance < ratio * b.distance]
        if len(raw) < need:
            continue
        p1 = np.float32([k1[i].pt for i, _ in raw])
        p2 = np.float32([k2[j].pt for _, j in raw])
        return p1, p2
    return None, None


def vertical_shear(p1, p2, H, W):
    """Fit dy = a + b*x + c*y over inliers; return the affine that moves the right eye into line."""
    import cv2
    F, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 1.5, 0.999)
    if F is None:
        return np.array([[1, 0, 0], [0, 1, 0]], np.float32), dict(ok=False, reason="no F")
    inl = mask.ravel().astype(bool)
    q1, q2 = p1[inl], p2[inl]
    dv = q2[:, 1] - q1[:, 1]
    A = np.column_stack([np.ones(len(dv)), q1[:, 0], q1[:, 1]])
    coef, *_ = np.linalg.lstsq(A, dv, rcond=None)
    res = dv - A @ coef
    M = np.array([[1, 0, 0], [coef[1], 1 + coef[2], coef[0]]], np.float32)
    return M, dict(ok=True, inliers=int(inl.sum()), matches=len(inl),
                   dv_p90_before=float(np.percentile(np.abs(dv), 90)),
                   dv_p90_after=float(np.percentile(np.abs(res - np.median(res)), 90)),
                   du_median=float(np.median(q1[:, 0] - q2[:, 0])))


def disparity_with_lrc(g1, g2, num_disp=192, block=5):
    """SGBM plus a left-right consistency mask, computed with the flip trick that makes it valid."""
    import cv2
    p = dict(minDisparity=0, numDisparities=num_disp, blockSize=block,
             P1=8 * block * block, P2=32 * block * block,
             disp12MaxDiff=-1, uniquenessRatio=5, speckleWindowSize=0, speckleRange=0,
             mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d = cv2.StereoSGBM_create(**p).compute(g1, g2).astype(np.float32) / 16.0
    H, W = d.shape
    dr = cv2.flip(cv2.StereoSGBM_create(**p).compute(cv2.flip(g2, 1), cv2.flip(g1, 1)),
                  1).astype(np.float32) / 16.0
    xs = np.arange(W)[None, :].repeat(H, 0)
    xr = np.clip((xs - d).astype(int), 0, W - 1)
    lr = dr[np.arange(H)[:, None], xr]
    conf = (np.abs(lr - d) < 1.0) & (d > 0.5)
    return d, conf


def box_stats(disp, conf, box):
    x0, y0, x1, y1 = [int(v) for v in box]
    d = disp[y0:y1, x0:x1]
    c = conf[y0:y1, x0:x1]
    sel = c & (d > 0.5) & np.isfinite(d)
    if sel.sum() < 200:
        return None
    return dict(box_px=[x0, y0, x1, y1], width_px=int(x1 - x0), height_px=int(y1 - y0),
                disparity_px=float(np.median(d[sel])), n_valid=int(sel.sum()),
                coverage=float(sel.mean()))


def prepare_arrays(L, R, num_disp):
    """Align and match an already-split pair that lives in memory.

    Photos arrive as a file, video frames arrive as decoded arrays; the geometry is identical, so
    the work lives here and both entry points go through it.
    """
    import cv2
    g1 = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(R, cv2.COLOR_BGR2GRAY)
    p1, p2 = correspondences(g1, g2)
    if p1 is None:
        raise SystemExit("not enough correspondences -- cannot align the pair")
    M, geo = vertical_shear(p1, p2, L.shape[0], L.shape[1])
    Rc = cv2.warpAffine(R, M, (R.shape[1], R.shape[0]), flags=cv2.INTER_LINEAR)
    g2c = cv2.cvtColor(Rc, cv2.COLOR_BGR2GRAY)
    d, conf = disparity_with_lrc(g1, g2c, num_disp)
    geo.update(disparity_median=float(np.median(d[conf])) if conf.any() else 0.0,
               disparity_valid=float(conf.mean()),
               sharpness=sharpness(g1),
               n_matches=int(len(p1)))
    # A linear shear can only fix a pair whose vertical offset is nearly constant. The working
    # photos land at 0.8-2.2 px after correction; a pair captured with the cameras out of line stays
    # far above that and no dense match from it means anything. Gate it here so no caller publishes
    # a number derived from it.
    ALIGN_LIMIT = 8.0
    if geo.get("dv_p90_after", 0.0) > ALIGN_LIMIT:
        geo["ok"] = False
        geo["reason"] = (f"左右目垂直错位 {geo.get('dv_p90_before', 0):.1f} px，"
                         f"线性校正后仍剩 {geo['dv_p90_after']:.1f} px"
                         f"（可用范围 <{ALIGN_LIMIT:.0f} px）—— 不是正常的刚性双目对")
    elif not geo.get("ok", True):
        geo["reason"] = geo.get("reason", "alignment failed")
    return L, g2c, d, conf, geo


def prepare_full(path, num_disp):
    """Like prepare, but also returns the shear-aligned right eye.

    Callers that verify a disparity by template matching need the *corrected* right image. The
    original prepare glued only the disparity field, so a caller had to re-split and re-warp on its
    own -- and one of them warped by the identity, silently matching the left eye against an
    unaligned right one.
    """
    L, R = split_pair(path)
    return prepare_arrays(L, R, num_disp)


def prepare(path, num_disp):
    """Split, correct the vertical shear, and match. Returns the left eye and the disparity field."""
    import cv2
    L, R = split_pair(path)
    g1 = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(R, cv2.COLOR_BGR2GRAY)
    p1, p2 = correspondences(g1, g2)
    if p1 is None:
        raise SystemExit("not enough correspondences -- cannot align the pair")
    M, geo = vertical_shear(p1, p2, L.shape[0], L.shape[1])
    Rc = cv2.warpAffine(R, M, (R.shape[1], R.shape[0]), flags=cv2.INTER_LINEAR)
    d, conf = disparity_with_lrc(g1, cv2.cvtColor(Rc, cv2.COLOR_BGR2GRAY), num_disp)
    geo.update(disparity_median=float(np.median(d[conf])) if conf.any() else 0.0,
               disparity_valid=float(conf.mean()))
    return L, d, conf, geo


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--auto", action="store_true", help="align, match, report quality")
    ap.add_argument("--boxes", default="", help="x0,y0,x1,y1:name; ... (semicolon separated)")
    ap.add_argument("--reference", default="", help="x0,y0,x1,y1:name:known_width_mm")
    ap.add_argument("--baseline-mm", type=float, default=0.0)
    ap.add_argument("--num-disp", type=int, default=192)
    ap.add_argument("--out", default="out/beampro/objects.json")
    ap.add_argument("--png", default="out/beampro/annotated.png")
    a = ap.parse_args()

    import cv2

    L, disp, conf, geo = prepare(a.image, a.num_disp)
    log(f"[stereo] {a.image}  eye {L.shape[1]}x{L.shape[0]}")
    log(f"[stereo] vertical residual |dv| p90 {geo.get('dv_p90_before', 0):.2f} px "
        f"-> {geo.get('dv_p90_after', 0):.2f} px after shear correction")
    log(f"[stereo] disparity median {geo.get('disparity_median', 0):.1f} px, "
        f"LRC-valid {geo.get('disparity_valid', 0)*100:.0f}% of pixels")

    specs = []
    for part in a.boxes.split(";"):
        part = part.strip()
        if not part:
            continue
        rng, _, nm = part.partition(":")
        specs.append(([int(v) for v in rng.split(",")], nm.strip() or "object"))

    if not specs:
        return 0

    baseline = a.baseline_mm / 1000.0 if a.baseline_mm > 0 else None

    if a.reference:
        rng, _, rest = a.reference.partition(":")
        nm, _, known = rest.partition(":")
        st = box_stats(disp, conf, [int(v) for v in rng.split(",")])
        if st is None:
            log("[stereo] reference region has too little valid disparity")
            return 1
        known_m = float(known) / 1000.0
        baseline = known_m * st["disparity_px"] / st["width_px"]
        log(f"[stereo] reference {nm}: {known_m*1000:.0f} mm over {st['width_px']} px at "
            f"{st['disparity_px']:.1f} px disparity")
        log(f"[stereo] => baseline B = {baseline*1000:.1f} mm   (focal length cancels, not needed)")

    rows, vis = [], L.copy()
    from annotate_boxes import draw as draw_boxes
    for box, nm in specs:
        st = box_stats(disp, conf, box)
        if st is None:
            log(f"  {nm:8s} no usable disparity")
            continue
        row = dict(name=ZH.get(nm.lower(), nm), box=box, **st)
        if baseline:
            row["width_m"] = baseline * st["width_px"] / st["disparity_px"]
            row["height_m"] = baseline * st["height_px"] / st["disparity_px"]
            # relative disparity error ~0.5 px; this is the honest error bar on the size
            row["uncertainty_m"] = row["width_m"] * (0.5 / st["disparity_px"])
        rows.append(row)
        label = row["name"]
        if baseline:
            log(f"  {label:6s} {row['width_m']*100:6.1f} x {row['height_m']*100:6.1f} cm "
                f"+/-{row['uncertainty_m']*100:.1f} cm   disp {st['disparity_px']:5.1f} px  "
                f"cov {st['coverage']*100:3.0f}%")
        else:
            log(f"  {label:6s} unitless {st['width_px']/st['disparity_px']:.3f} "
                f"(= width/baseline)   disp {st['disparity_px']:.1f} px")


    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(
        image=a.image, baseline_m=baseline, geometry=geo,
        formula="L = B * l_px / d  -- the focal length cancels", objects=rows),
        indent=1), encoding="utf-8")
    # Chinese labels need a CJK font, which OpenCV's Hershey text cannot draw
    items = []
    for row in rows:
        if baseline:
            e = [row["width_m"], row["height_m"]]
            info = dict(name=row["name"], dims_cm=[round(v * 100, 1) for v in e],
                        height_cm=None, err_abs_cm=round(row["uncertainty_m"] * 100, 1),
                        err_pct=round(row["uncertainty_m"] / max(e[0], 1e-9) * 100, 1),
                        distance_m=None, reliable=row["uncertainty_m"] < 0.3 * e[0])
        else:
            info = dict(name=row["name"], dims_cm=[], height_cm=None, err_abs_cm=None,
                        err_pct=None, distance_m=None, reliable=True)
        items.append(dict(box=row["box"], info=info))
    Path(a.png).parent.mkdir(parents=True, exist_ok=True)
    if items:
        draw_boxes(L, items, a.png, scale_bar=False)
    else:
        cv2.imwrite(a.png, vis)
    log(f"[stereo] {len(rows)} objects -> {a.out}, {a.png}")
    return 0
