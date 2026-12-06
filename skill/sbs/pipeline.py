"""The one place that turns a stereo photo and a box into a number.

Everything the old skill got wrong comes from having three code paths that each computed a "width"
and gave it the same field name. So this module is deliberately thin and singular:

    analyze(image, box, name) -> Result

One function, one dictionary, one meaning per field. Fields that are only plausibility cues carry
a `_diagnostic` suffix and a `quotable: False` marker, so a caller cannot pick them up by accident.

The stages, in order, each of which can refuse:

    load        split the side-by-side pair, check it is a pair at all
    stereo      dense disparity with left-right consistency, and the vertical-alignment gate
    scale       one disparity for the object, from template consensus with an SGBM cross-check
    extent      box -> silhouette -> width and height
    guards      two-surface detection, plausibility against known sizes
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .vendor import size, stereo

EXIT_OK, EXIT_ERROR, EXIT_REFUSED = 0, 1, 2

# Objects whose size is known well enough to notice a gross error. A single value, or several for
# objects that can be seen along different axes. Used to warn, never to correct.
PRIORS_CM = size.PRIORS


def fov_to_focal(eye_w: int, eye_h: int, fov_deg: float, kind: str = "diagonal") -> float:
    """Focal length in pixels from a published field of view.

    A quoted "86°" is almost always the diagonal, but the same number read as horizontal or
    vertical gives focal lengths 1.2x apart, and 1.67x from corner to corner. That matters only for
    distance: every size is f-free. So the convention is a parameter, defaults to the diagonal
    because that is what vendors print, and is echoed in the result.
    """
    base = {"diagonal": math.hypot(eye_w, eye_h), "horizontal": eye_w, "vertical": eye_h}[kind]
    return (base / 2.0) / math.tan(math.radians(fov_deg / 2.0))


def analyze(image, box, name, *, baseline_mm=50.0, mode="auto", polarity="auto",
            width_line="centroid", fov_deg=86.0, fov_kind="diagonal",
            prepare_disp=192, solid=False) -> dict:
    """Measure one object. Returns a Result dict; never raises for a measurable input.

    `result["status"]` is `"ok"` or `"refused"`. Only when it is `"ok"` do `width_cm` and
    `height_cm` carry a measurement.
    """
    res = dict(
        kind="measurement", image=str(image), name=name, box=[int(v) for v in box],
        status="ok", reason="",
        width_cm=None, height_cm=None, width_method=None,
        distance_m=None,
        scale_disparity_px=None, scale_method=None, repeatability_pct=None,
        dv_p90_px=None, lrc_pct=None, sharpness=None,
        suspicious=None, quotable_fields=["width_cm", "height_cm", "distance_m"],
        warnings=[],
    )
    B = baseline_mm / 1000.0

    # ---- stage: load ---------------------------------------------------------------
    path = Path(image)
    if not path.exists():
        res.update(status="refused", reason=f"file not found: {path}")
        return res
    try:
        L, R = stereo.split_pair(str(path))
    except Exception as e:
        res.update(status="refused", reason=f"not a side-by-side pair ({type(e).__name__})")
        return res
    eye_h, eye_w = L.shape[:2]
    res["per_eye"] = [eye_w, eye_h]
    res["aspect"] = round(eye_w / eye_h, 3)
    f = fov_to_focal(eye_w, eye_h, fov_deg, fov_kind)
    res["focal_px_diagnostic"] = round(f, 1)
    res["fov_read_as"] = f"{fov_deg:g} deg {fov_kind}"

    # ---- stage: stereo -------------------------------------------------------------
    Ll, gray_r, disp, conf, geo = stereo.prepare_arrays(L, R, prepare_disp)
    res["dv_p90_px"] = round(float(geo.get("dv_p90_after", 0.0)), 2)
    res["lrc_pct"] = round(float(conf.mean()) * 100, 0)
    res["sharpness"] = round(float(stereo.sharpness(Ll)), 1)
    if not geo.get("ok", True):
        res.update(status="refused", reason=f"stereo pair unusable: {geo.get('reason', '')}")
        return res

    x0, y0, x1, y1 = [int(v) for v in box]
    if not (0 <= x0 < x1 <= eye_w and 0 <= y0 < y1 <= eye_h):
        res.update(status="refused",
                   reason=f"box outside the frame; the left eye is {eye_w}x{eye_h}")
        return res

    # ---- stage: scale + extent ------------------------------------------------------
    import cv2
    gray = cv2.cvtColor(Ll, cv2.COLOR_BGR2GRAY)
    m, _ = size.measure(Ll, Ll, disp, conf, gray, gray_r, [x0, y0, x1, y1], name, B, f,
                        mode=mode, polarity=polarity, width_line=width_line)
    if m.get("status") != "ok":
        res.update(status="refused", reason=str(m.get("status") or "measurement refused"))
        for k in ("layer_a_px", "layer_b_px", "layer_b_share", "scale_disparity_px"):
            if k in m:
                res[k] = m[k]
        return res

    res.update(
        width_cm=m["width_cm"], height_cm=m["height_cm"],
        width_method=m.get("width_method"),
        distance_m=m.get("range_m"),
        scale_disparity_px=m.get("disparity_px"),
        scale_method=m.get("scale_source"),
        repeatability_pct=m.get("repeatability_pct"),
        suspicious=m.get("suspicious"),
        # non-quotable extras, named so they cannot be mistaken for the result
        width_centroid_cm_diagnostic=m.get("width_centroid_cm"),
        width_front_cm_diagnostic=m.get("width_front_cm"),
        width_ambiguous=m.get("width_ambiguous"),
        spans_depth=m.get("spans_depth"),
    )

    # ---- stage: notes, not gates ----------------------------------------------------
    #
    # These used to refuse. They no longer do, by decision: the box is drawn by the operator, so
    # whether it encloses the right thing is the operator's responsibility, not this function's.
    # What remains here is information the reader needs in order to decide how much to trust the
    # number -- printed alongside it, never in place of it.
    if res["lrc_pct"] is not None and res["lrc_pct"] < 25:
        res["warnings"].append(
            f"left-right consistency only {res['lrc_pct']:.0f}% (<25%): the dense match failed "
            f"over much of the frame")
    rep = res["repeatability_pct"]
    if rep is not None and rep > 8.0:
        res["warnings"].append(
            f"scale repeatability {rep:.1f}% (>8%): twelve template sizes and offsets disagree")
    if res["spans_depth"]:
        res["warnings"].append(
            "the object spans depth, so width and height are a silhouette projection, not a "
            "fronto-parallel face")

    # ---- stage: volume box (optional) ------------------------------------------------
    #
    # The near face is where the disparity is largest; the far face is the other end of the
    # object's depth band. Thickness needs the focal length (Z = f·B/d), which is the one quantity
    # here that depends on the published field of view, so it is labelled as such. The back face's
    # *projection* is focal-free: u_back = c + (u_front − c)·(d_far/d_near), and that is what the
    # drawing uses.
    if solid:
        x0, y0, x1, y1 = [int(v) for v in box]
        sd = disp[y0:y1, x0:x1]
        sc = conf[y0:y1, x0:x1]
        band = sd[sc & (sd > 0.5)]
        if band.size >= 500:
            # Use the object's own depth layer, not the whole box: a box around a chair also
            # contains the floor and the wall, and their two metres of range would be reported as
            # the chair's thickness. Centre on the median and keep the tight band.
            med_b = float(np.median(band))
            mad_b = float(np.median(np.abs(band - med_b)))
            core = band[np.abs(band - med_b) <= max(3.0 * mad_b, 0.10 * med_b)]
            if core.size < 200:
                core = band
            d_hi = float(np.percentile(core, 90))     # larger disparity = nearer face
            d_lo = float(np.percentile(core, 10))
            if d_lo > 0.5 and d_hi > d_lo:
                z_near = f * B / d_hi
                z_far = f * B / d_lo
                res["near_m"] = round(z_near, 2)
                res["far_m"] = round(z_far, 2)
                res["depth_span_cm"] = round((z_far - z_near) * 100, 1)
                res["back_scale"] = round(d_lo / d_hi, 3)
                # A depth span is a thickness only when the object faces the camera; at a tilt the
                # same number is mostly the tilt. Say which one it is rather than guessing.
                res["depth_note"] = (
                    "fronto-parallel: this span is close to a real thickness"
                    if d_lo / d_hi > 0.90 else
                    "contains tilt, not a thickness: the near and far faces differ by more than "
                    "10% in depth")
        else:
            res["warnings"].append("volume box skipped: too few valid disparity pixels in the box")

    return res


def plausibility(res: dict) -> str:
    """Human-readable note when the measured size is far from what this object usually is."""
    w, h, name = res.get("width_cm"), res.get("height_cm"), res.get("name", "")
    if w is None or h is None:
        return ""
    sus = size.plausibility(name, w, h)
    return sus or ""


RECORD_FIELDS = {
    "width_cm": "measured width in centimetres — quote this",
    "height_cm": "measured height in centimetres — quote this",
    "width_method": "which algorithm produced width_cm: mask_integration | silhouette_3d | box_ratio",
    "distance_m": "camera-to-object distance; depends on the focal length, so treat as approximate",
    "repeatability_pct": "spread of twelve template matches — the confidence number",
    "scale_disparity_px": "the disparity actually used in L = B·l_px/d — check the arithmetic",
    "dv_p90_px": "residual vertical misalignment of the pair; >8 px means not rigid stereo",
    "lrc_pct": "left-right consistency; <25% means the dense match failed",
    "width_centroid_cm_diagnostic": "NON-QUOTABLE alternate estimator (centroid vs front edge)",
    "width_front_cm_diagnostic": "NON-QUOTABLE alternate estimator",
}
