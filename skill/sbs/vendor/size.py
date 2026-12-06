"""One entry point: stereo pair in, millimetres and metres out.

What is measurable and what it costs:

    width   X = (u - cx) * B / d        no focal length needed  -> reliable
    height  Y = (v - cy) * B / d        no focal length needed  -> reliable
    depth   Z = f * B / d               needs f                 -> +/-25% here
    range   Z = f * B / d               needs f                 -> same caveat

The focal length cancels out of X and Y because the depth itself is f*B/d: the f in the projection
and the f in the depth divide out. It does NOT cancel for depth, because depth is measured along
the optical axis. So a size in the image plane is trustworthy and a distance is not, which is the
opposite of the usual intuition and worth stating plainly.

Everything is measured per pixel and then reduced, never from one median disparity: a tall cabinet
has 128 px of disparity at the top and 71 px at the bottom, and a single median gives 1.33 m for an
object that is 1.12 m.

    python tools/stereo_measure.py data/beampro/s1.bin \
        --boxes "290,205,1060,700:显示器;225,790,935,965:键盘" \
        --baseline-mm 50 --out out/measure.json --png out/measure.png
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# Typical face dimensions in cm, used ONLY to flag a suspicious result. These must never adjust a
# measurement: feeding the answer back in would make the tool agree with itself. A keyboard measured
# at 72.8 cm is not "corrected to 44", it is reported together with the fact that keyboards are ~44.
# Typical dimensions in cm. A LIST, not an ordered pair: which physical axis lands on the camera's
# horizontal depends on the viewing angle, and the same mouse measured from the side reports
# (length, height) while from above it reports (length, width). Both are correct.
PRIORS = {
    "键盘": [44.0, 13.5, 2.5], "keyboard": [44.0, 13.5, 2.5],
    "显示器": [52.7, 29.6, 6.0], "monitor": [52.7, 29.6, 6.0],
    "笔记本": [32.0, 21.0, 1.6], "laptop": [32.0, 21.0, 1.6],
    "平板": [25.5, 16.6, 0.7], "tablet": [25.5, 16.6, 0.7],
    "鼠标": [12.5, 8.4, 5.1], "mouse": [12.5, 8.4, 5.1],
    "手机": [15.5, 7.5, 0.8], "phone": [15.5, 7.5, 0.8],
    "机柜": [80.0, 60.0, 112.0], "rack": [80.0, 60.0, 112.0],
    "电脑主机": [42.0, 18.0, 42.0], "tower": [42.0, 18.0, 42.0],
    "椅子": [65.0, 60.0, 95.0], "chair": [65.0, 60.0, 95.0],
    "杯垫": [9.5, 9.5, 1.0], "coaster": [9.5, 9.5, 1.0],
}


def plausibility(name, w_cm, h_cm):
    """Flag a result that is far from what this kind of object usually measures."""
    key = name.strip().lower()
    dims = PRIORS.get(key) or PRIORS.get(name.strip())
    if not dims:
        return None
    tol = 0.30
    out = []
    for label, val in (("宽", w_cm), ("纵", h_cm)):
        if not val:
            continue
        # the closest of the object's typical dimensions, whatever the ordering
        best = min(dims, key=lambda d: abs(val - d))
        if abs(val - best) / best > tol:
            out.append(f"{label} {val:.1f} 与常见尺寸 {sorted(dims, reverse=True)} 都不符")
    return "；".join(out) if out else ""


ZH = {"monitor": "显示器", "keyboard": "键盘", "mouse": "鼠标", "tablet": "平板",
      "laptop": "笔记本", "backpack": "背包", "bag": "背包", "bottle": "水瓶",
      "chair": "椅子", "door": "门", "desk": "桌子", "cup": "杯子", "phone": "手机",
      "rack": "机柜", "cabinet": "机柜", "box": "箱子"}


def log(m):
    print(m, flush=True)


def imread_unicode(path):
    import cv2
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    except Exception:
        return None


def focal_from_fov(width, height, fov_deg, kind):
    """f in pixels from a field-of-view figure. `kind` matters a lot: 86 deg gives 1544..2574 px."""
    ar = width / height
    if kind == "diag":
        h = 2 * math.atan(math.tan(math.radians(fov_deg) / 2) * (ar / math.hypot(ar, 1)))
        return width / (2 * math.tan(h / 2))
    if kind == "horiz":
        return width / (2 * math.tan(math.radians(fov_deg) / 2))
    return height / (2 * math.tan(math.radians(fov_deg) / 2))


def build_mask(gray, disp, conf, box, mode="auto", target_disp=None):
    """Silhouette inside the box.

    The object may be the dark thing on a bright desk or the bright thing on a dark wall, so both
    polarities are tried and the larger plausible blob wins. Checking "dark" first and taking the
    first that passes a size test selected the monitor's black bezel instead of its bright screen.
    """
    import cv2
    x0, y0, x1, y1 = [int(v) for v in box]
    H, W = gray.shape
    x0, x1 = max(0, x0), min(W, x1)
    y0, y1 = max(0, y0), min(H, y1)
    roi = gray[y0:y1, x0:x1]
    whole = np.zeros((H, W), bool)
    whole[y0:y1, x0:x1] = True
    valid = conf & (disp > 0.5)
    if roi.size == 0 or mode == "box":
        return whole & valid, "box"

    cands = []
    for tag, cond in (("dark", roi < np.percentile(roi, 35)),
                      ("bright", roi > np.percentile(roi, 65))):
        if mode not in ("auto", tag):
            continue
        # silhouette from grey level alone. Requiring a valid disparity here fragments the object
        # into pieces too small to pass the size gate (LRC passes 23-29%), and what survives is the
        # wall behind it -- which is how a dark cabinet got measured as its bright background.
        sub = cond.astype(np.uint8)
        sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(sub, 8)
        if n < 2:
            continue
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        area = float(st[i, cv2.CC_STAT_AREA])
        # 5%, not 10%: with LRC passing only a quarter of the pixels a genuine object can land just
        # under a tenth of its own box and be rejected as a detail
        if area < 0.05 * roi.size:
            continue
        comp = (lab == i)
        dsel = disp[y0:y1, x0:x1][comp & (disp[y0:y1, x0:x1] > 0.5)]
        dmed = float(np.median(dsel)) if dsel.size > 50 else None
        cands.append(dict(area=area, tag=tag, comp=comp, d=dmed))
    if not cands:
        return whole & valid, "box (segmentation failed)"

    # pick the polarity whose disparity agrees with the region's core, not the largest blob: around
    # the cabinet the largest bright blob is the wall behind it
    if target_disp is not None:
        scored = [c for c in cands if c["d"] is not None]
        if scored:
            scored.sort(key=lambda c: (abs(c["d"] - target_disp), -c["area"]))
            pick = scored[0]
        else:
            pick = max(cands, key=lambda c: c["area"])
    else:
        pick = max(cands, key=lambda c: c["area"])
    full = np.zeros((H, W), bool)
    full[y0:y1, x0:x1] = pick["comp"]
    return full & valid, pick["tag"]


def repeatability(gray, gray_r, cx, cy, max_disp=500, scale=None):
    """Disparity at one point, matched with twelve different template sizes and offsets.

    A single peak's correlation is not a confidence: on a textureless surface the whole correlation
    surface is flat and the top score is meaningless. Repeating the match and asking whether the
    answer moves is the test that actually separates "measured" from "guessed".
    """
    import cv2
    g1 = gray.astype(np.float32)
    g2 = gray_r.astype(np.float32)
    # Template size must follow the object. Fixed 100-190 px templates are larger than a mouse that
    # spans 104 px in a wide shot, so the patch is all background and every match fails.
    if scale:
        base = max(24, int(scale))
        sizes = [max(16, int(base * f)) for f in (0.30, 0.40, 0.50, 0.62)]
        offs = [int(-base * 0.15), 0, int(base * 0.15)]
    else:
        sizes = [100, 130, 160, 190]
        offs = [-30, 0, 30]
    ds = []
    for pw in sizes:
        for off in offs:
            px, py = int(cx + off), int(cy + off)
            h2 = pw // 2
            if py - h2 < 0 or py + h2 >= g1.shape[0] or px - h2 < 0 or px + h2 >= g1.shape[1]:
                continue
            tpl = g1[py - h2:py + h2, px - h2:px + h2]
            x0 = max(0, px - max_disp)
            strip = g2[py - h2:py + h2, x0:px + max(20, pw)]
            if strip.shape[1] <= pw + 2:
                continue
            res = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED).ravel()
            j = int(np.argmax(res))
            if res[j] < 0.4:
                continue
            ds.append(px - (x0 + j + h2))
    if len(ds) < 6:
        return None
    ds = np.array(ds, float)
    med = float(np.median(ds))
    if med <= 0:
        # a leftwards match is not a disparity for this geometry; report it rather than divide by it
        return dict(disparity=med, mad=float(np.median(np.abs(ds - med))), n=len(ds),
                    spread_pct=999.0, negative=True)
    mad = float(np.median(np.abs(ds - med)))
    return dict(disparity=med, mad=mad, n=len(ds),
                spread_pct=100.0 * mad / med if med else 999.0)


def integrate_rows(disp, conf, gray, box, polarity, B):
    """Height and width by integrating B/d along each image line.

    Every line in the box counts. An earlier version skipped lines whose object coverage was under
    40%, which silently shortened an object wherever the silhouette broke (a reflective glass door
    dropped 25% of the cabinet's rows). Lines without a usable disparity are filled by interpolation
    instead of being dropped.
    """
    x0, y0, x1, y1 = [int(v) for v in box]
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    import cv2
    sub_d = disp[y0:y1, x0:x1]
    sub_c = conf[y0:y1, x0:x1]
    ok = sub_c & (sub_d > 0.5)
    # object pixels by Otsu; a row counts only where the object is actually present, otherwise the
    # wall behind it supplies the disparity and the extent grows by a quarter
    t, _ = cv2.threshold(roi.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    obj = (roi < t) if polarity == "dark" else (roi >= t)

    def line_medians(axis):
        n = sub_d.shape[axis]
        other = sub_d.shape[1 - axis]
        vals = np.full(n, np.nan)
        for i in range(n):
            dd = sub_d[i, :] if axis == 0 else sub_d[:, i]
            kk = ok[i, :] if axis == 0 else ok[:, i]
            oo = obj[i, :] if axis == 0 else obj[:, i]
            if oo.sum() < 0.30 * other:      # object not really present on this line
                continue
            v = dd[oo & kk]
            if v.size >= 20:
                vals[i] = float(np.median(v))
        return vals

    def total(vals):
        good = ~np.isnan(vals)
        if good.sum() < 0.3 * vals.size:
            return None
        idx = np.arange(vals.size)
        filled = np.interp(idx, idx[good], vals[good])
        return float(np.sum(B / filled)), int(good.sum()), int(vals.size)

    rv = line_medians(0)
    cv_ = line_medians(1)
    tr = total(rv)
    tc = total(cv_)
    if tr is None or tc is None:
        return None
    return dict(height_cm=tr[0] * 100, width_cm=tc[0] * 100,
                rows=tr[1], of_rows=tr[2], cols=tc[1], of_cols=tc[2])


def width_by_rows(disp, conf, gray, box, polarity, B):
    """Lateral size: each row contributes its own extent and its own disparity.

    Taking one disparity for the whole object leaks its depth gradient into the lateral size, and
    taking the front edge alone is worse on shallow objects whose box bottom sits on the desk. Using
    both quantities from the same row is self-consistent and fixes both cases.
    """
    import cv2
    x0, y0, x1, y1 = [int(v) for v in box]
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return None, None
    t, _ = cv2.threshold(roi.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    obj = (roi < t) if polarity == "dark" else (roi >= t)
    sub_d = disp[y0:y1, x0:x1]
    sub_c = conf[y0:y1, x0:x1]
    vals = []
    for j in range(obj.shape[0]):
        m = obj[j] & sub_c[j] & (sub_d[j] > 0.5)
        idx = np.nonzero(m)[0]
        if idx.size < 30:
            continue
        ext = float(idx.max() - idx.min())
        vals.append(B * ext / float(np.median(sub_d[j][m])))
    if len(vals) < 5:
        return None, None
    return float(np.median(vals)) * 100, len(vals)


def measure(L, R, disp, conf, gray, gray_r, box, name, B, f, guard=False, mode="auto", polarity="auto",
            width_line="centroid", scale_source="auto"):
    """Width, height, depth and range for one region.

    Two paths, chosen by whether the object's own disparity varies:

      flat      extent = box size, scale = one disparity        (monitor, keyboard, tablet)
      spanning  extent = 3D back-projection of the silhouette   (tall cabinet, tilted panel)

    The back-projection path needs the silhouette, not the box: the box around the cabinet includes
    the floor, and a floor point at a different range stretches the vertical extent to 1.55 m for a
    1.12 m cabinet.
    """
    import cv2
    H, W = gray.shape
    x0, y0, x1, y1 = [int(v) for v in box]
    box_area = max(1, (x1 - x0) * (y1 - y0))

    mask_box, _ = build_mask(gray, disp, conf, box, "box")
    ys, xs = np.nonzero(mask_box)
    dv = disp[ys, xs]
    if len(dv) < 500:
        return dict(name=name, status="no valid disparity in box"), None

    mh, mh2 = int((y1 - y0) * 0.25) + y0, int((y1 - y0) * 0.75) + y0
    mw, mw2 = int((x1 - x0) * 0.25) + x0, int((x1 - x0) * 0.75) + x0
    core = (xs > mw) & (xs < mw2) & (ys > mh) & (ys < mh2)
    ref = dv[core] if core.sum() > 200 else dv
    target = float(np.median(ref))
    mask_seg, how = build_mask(gray, disp, conf, box, "auto", target_disp=target)
    probe = (float(np.median(xs[core])), float(np.median(ys[core]))) if core.sum() > 200 \
        else (float(np.median(xs)), float(np.median(ys)))
    med = float(np.median(ref))
    mad = float(np.median(np.abs(ref - med)))
    keep = np.abs(dv - med) < max(4.0 * mad, 3.0)
    if keep.sum() > 1000:
        med2 = float(np.median(dv[keep]))
        mad2 = float(np.median(np.abs(dv[keep] - med2)))
        k2 = np.abs(dv - med2) < max(4.0 * mad2, 2.5)
        if k2.sum() > 1000:
            keep, med, mad = k2, med2, mad2
    if med <= 0 or keep.sum() < 500:
        return dict(name=name, status="disparity unusable"), None

    # SGBM is not always sane. On 1920x1080 video frames of a plain desk it passed left-right
    # consistency on only 11-14% of pixels and returned a near-constant 188 px whatever the camera
    # did, while template matching at the object reported 489, 334 and 592 px across the same three
    # frames. A stable template consensus beats a dense map that has lost the plot.
    rep0 = repeatability(gray, gray_r,
                         float(np.median(xs[keep])), float(np.median(ys[keep])),
                         scale=min(x1 - x0, y1 - y0))
    sgbm_med = float(med)
    if scale_source == "template":
        if rep0 is None or rep0.get("spread_pct", 999) > 8.0 or rep0["disparity"] <= 0:
            # Asked for a template scale and there is none. SGBM on this kind of frame returned a
            # constant that ignored camera motion, so reporting its number would be inventing one.
            return dict(name=name, status="no reliable scale (template failed, SGBM untrustworthy)",
                        sgbm_disparity_px=round(sgbm_med, 1)), None
        use_tpl = True
    elif scale_source == "sgbm":
        use_tpl = False
    else:
        use_tpl = (rep0 is not None and rep0.get("spread_pct", 999) <= 5.0
                   and rep0["disparity"] > 0
                   and abs(rep0["disparity"] - sgbm_med) / sgbm_med > 0.15)
    if use_tpl:
        med = float(rep0["disparity"])

    # --- guard: refuse when the box holds two competing surfaces.
    #
    # A box around an object also contains whatever is behind it. When the background carries more
    # contrast than the object -- a black tower in front of a bright wall -- template matching locks
    # onto the background and returns a scale that is confidently wrong: this exact case gave
    # 40.1 x 72.0 cm for a desktop tower with 0.0% repeatability, and every downstream sanity check
    # passed because a stable wrong number looks precise.
    #
    # Comparing the chosen disparity with the mask's own distribution cannot catch this, because
    # the mask is built from the same wrong choice. So look at *every* valid disparity in the box
    # and ask whether a second surface carries comparable weight.
    _bd = disp[y0:y1, x0:x1]
    _bc = conf[y0:y1, x0:x1]
    _bd = _bd[_bc & (_bd > 0.5)]
    if guard and len(_bd) > 500:
        _h, _e = np.histogram(_bd, bins=40)
        _i1 = int(np.argmax(_h))
        _p1 = float(_e[_i1] + _e[_i1 + 1]) / 2.0
        _m1 = float(_h[_i1])
        _h2 = _h.copy()
        lo = max(0, _i1 - 3)
        _h2[lo:_i1 + 4] = 0                       # ignore the neighbourhood of the first peak
        _i2 = int(np.argmax(_h2))
        _p2 = float(_e[_i2] + _e[_i2 + 1]) / 2.0
        _m2 = float(_h2[_i2])
        if _p1 > 0 and _m1 > 0 and _m2 / _m1 >= 0.5 and abs(_p2 - _p1) / _p1 > 0.30:
            return dict(
                name=name,
                status=(f"two competing surfaces in the box: {_p1:.0f} px "
                        f"({_m1 / len(_bd) * 100:.0f}%) and {_p2:.0f} px "
                        f"({_m2 / len(_bd) * 100:.0f}%), separated by "
                        f"{abs(_p2 - _p1) / _p1 * 100:.0f}%; the scale could belong to the "
                        f"background. Tighten the box until one layer dominates."),
                layer_a_px=round(_p1, 1), layer_b_px=round(_p2, 1),
                layer_b_share=round(_m2 / len(_bd), 2),
                scale_disparity_px=round(med, 1),
                box=[x0, y0, x1, y1],
            ), None

    X = (xs - W / 2) * B / dv
    Y = (ys - H / 2) * B / dv
    Z = f * B / np.maximum(dv, 0.5)

    if mode == "tall":
        spans_depth = True
    elif mode == "flat":
        spans_depth = False
    else:
        spans_depth = (mad / med) > 0.10
    if polarity != "auto":
        how = polarity
    seg_frac = mask_seg.sum() / box_area

    # width measured on a single-depth line when asked: the object's own depth gradient otherwise
    # leaks into the lateral size
    # always estimate the front-line disparity, whatever width_line says: the disagreement between
    # the two estimates is the diagnostic for a depth gradient across the object
    band = max(3, int((y1 - y0) * 0.08))
    lo_, hi_ = max(y0, y1 - 1 - band), min(y1, y1 + band)
    selw = mask_box[lo_:hi_, x0:x1] & conf[lo_:hi_, x0:x1] & (disp[lo_:hi_, x0:x1] > 0.5)
    vwf = disp[lo_:hi_, x0:x1][selw]
    med_front = float(np.median(vwf)) if vwf.size >= 200 else med
    if width_line == "front":
        med_w = med_front
    elif width_line == "back":
        lo_b, hi_b = max(y0, y0 - band), min(y1, y0 + band)
        selb = mask_box[lo_b:hi_b, x0:x1] & conf[lo_b:hi_b, x0:x1] & (disp[lo_b:hi_b, x0:x1] > 0.5)
        vwb = disp[lo_b:hi_b, x0:x1][selb]
        med_w = float(np.median(vwb)) if vwb.size >= 200 else med
    else:
        med_w = med

    integ = None
    width_method = "unknown"
    # These four are only filled by the box-ratio branch below, but they are reported
    # unconditionally. Leaving them unset crashed the integration branch with
    # UnboundLocalError the first time a caller passed polarity="auto" to an object that the
    # integrator could handle -- a real end-to-end failure that unit-level tests missed because
    # every previous call happened to take the other branch.
    width_centroid_cm = None
    width_front_cm = None
    width_perrow_cm = None
    width_ambiguous = False
    if spans_depth:
        integ = integrate_rows(disp, conf, gray, box, how if how in ("dark", "bright") else None, B)
        if integ is not None and integ["rows"] >= 0.5 * integ["of_rows"] \
                and integ["cols"] >= 0.5 * integ["of_cols"]:
            width_cm = integ["width_cm"]
            height_cm = integ["height_cm"]
            extent_method = f"per-line integration ({integ['rows']} rows, {integ['cols']} cols)"
            width_method = "mask_integration"
            integ_ok = True
        else:
            integ_ok = False
    else:
        integ_ok = False

    if spans_depth and not integ_ok and 0.25 <= seg_frac <= 0.95:
        sy, sx = np.nonzero(mask_seg)
        sd = disp[sy, sx]
        ok = np.abs(sd - med) < max(4.0 * mad, 3.0)
        if ok.sum() < 500:
            sy, sx, sd = sy[ok], sx[ok], sd[ok]
        else:
            sy, sx, sd = sy[ok], sx[ok], sd[ok]
        Xs = (sx - W / 2) * B / sd
        Ys = (sy - H / 2) * B / sd
        width_cm = float(np.percentile(Xs, 98) - np.percentile(Xs, 2)) * 100
        height_cm = float(np.percentile(Ys, 98) - np.percentile(Ys, 2)) * 100
        extent_method = f"3D back-projection of silhouette ({how})"
        width_method = "silhouette_3d"
    elif not integ_ok:
        # Report both a whole-object and a front-edge width. No single choice is right for every
        # object: the centroid is right for shallow objects (keyboard 44.9 vs 44) and wrong by 15%
        # for the laptop, whose deck runs 128->153 px of disparity front to back. The disagreement
        # between the two is itself the diagnostic.
        w_cen = B * float(x1 - x0) / med * 100
        w_fro = B * float(x1 - x0) / med_front * 100
        width_cm = B * float(x1 - x0) / med_w * 100
        width_centroid_cm = w_cen
        width_front_cm = w_fro
        height_cm = B * float(y1 - y0) / med * 100
        extent_method = "box extent: front-line width, centroid width also reported"
        width_method = "box_ratio"
        w_rows, n_rows = width_by_rows(disp, conf, gray, box,
                                       polarity if polarity != "auto" else how, B)
        width_perrow_cm = w_rows
        width_ambiguous = (abs(w_fro - w_cen) / max(w_cen, 1e-6) > 0.08)
    else:
        width_centroid_cm = None
        width_front_cm = None
        width_perrow_cm = None
        width_ambiguous = False

    # one probe point can land on a textureless patch; try a few and keep the most repeatable
    rep = None
    for fx, fy in ((0.5, 0.5), (0.35, 0.45), (0.65, 0.55), (0.5, 0.3), (0.4, 0.65)):
        px_ = x0 + (x1 - x0) * fx
        py_ = y0 + (y1 - y0) * fy
        cand_ = repeatability(gray, gray_r, px_, py_, scale=min(x1 - x0, y1 - y0))
        if cand_ is not None and (rep is None or cand_["spread_pct"] < rep["spread_pct"]):
            rep = cand_
    if rep is None:
        status, conf_pct = "no texture -- not measurable", None
    elif rep["spread_pct"] > 8.0:
        status, conf_pct = "unstable disparity", round(rep["spread_pct"], 1)
    else:
        status, conf_pct = "ok", round(rep["spread_pct"], 1)

    # Depth uses the central spread, not p2..p98: a few surviving far pixels turned a flat tablet
    # into "260 cm deep". An object cannot be metres deeper than itself.
    # the band that selects inliers must use the disparity the pixels actually came from; only the
    # scale factor is allowed to come from elsewhere
    kz = Z[keep]
    dkz = dv[keep]
    kz = kz[np.abs(dkz - sgbm_med) < max(3.0 * mad, 0.12 * sgbm_med)]
    if kz.size < 50:
        kz = Z[keep]
    lrc = float(conf.mean())
    if lrc < 0.25:
        lrc_note = f"左目一致性仅 {lrc*100:.0f}%——稠密匹配大面积失败，尺度可能不可靠"
    else:
        lrc_note = ""
    suspect = plausibility(name, width_cm, height_cm)
    out = dict(
        name=name, status=status, suspicious=suspect, lrc_pct=round(lrc * 100, 0),
        lrc_note=lrc_note,
        mask_method=how, extent_method=extent_method,
        # A machine-readable name for the algorithm behind width_cm. Two exist and they disagree
        # by ~6% on a silhouette-terminated object, so a caller that needs to compare numbers
        # across runs has to know which one produced a given number.
        kind="measurement", width_method=width_method, height_method=width_method,
        spans_depth=bool(spans_depth), n_pixels=int(keep.sum()),
        width_cm=round(width_cm, 1), height_cm=round(height_cm, 1),
        # Only a fronto-parallel object's Z-spread is its thickness. On a tilted object the same
        # number is mostly the tilt: a 1 cm tablet leaning at 40 deg reports "40 cm deep".
        depth_cm=None if spans_depth else round(
            float(np.percentile(kz, 90) - np.percentile(kz, 10)) * 100, 1),
        depth_note=None if spans_depth else "",
        range_m=round(float(f * B / med), 2),
        range_min_m=round(float(np.percentile(kz, 2)), 2),
        range_max_m=round(float(np.percentile(kz, 98)), 2),
        disparity_px=round(med, 1), disparity_mad_px=round(mad, 1),
        sgbm_disparity_px=round(sgbm_med, 1),
        scale_source=("template consensus (SGBM disagreed)" if use_tpl else "SGBM"),
        width_disparity_px=round(med_w, 1), width_line=width_line,
        width_centroid_cm=None if width_centroid_cm is None else round(width_centroid_cm, 1),
        width_front_cm=None if width_front_cm is None else round(width_front_cm, 1),
        width_perrow_cm=None if width_perrow_cm is None else round(width_perrow_cm, 1),
        width_ambiguous=bool(width_ambiguous),
        repeatability_pct=conf_pct, box=[x0, y0, x1, y1],
    )
    return out, dict(X=X[keep], Y=Y[keep], box=[x0, y0, x1, y1])


# ---------------------------------------------------------------------- deprecated entry point
#
# This CLI predates scripts/measure.py and duplicates what it does, less well: it predates
# the verification gate, the provenance fields and the exit-code contract. It refuses to run so
# that nobody gets a number from a code path that is no longer maintained.
def main() -> int:  # noqa: F811  (kept only to answer --help politely)
    import sys as _sys
    print("[deprecated] stereo_measure.py 的命令行入口已废弃，请改用 measure：", file=_sys.stderr)
    print("    python scripts/measure.py --help", file=_sys.stderr)
    return 2
