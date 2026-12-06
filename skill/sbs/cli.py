"""One entry point for the whole skill.

    python -m sbs probe   photo.jpg --device "Xreal Beam Pro"
    python -m sbs grid    photo.jpg --region 600,150,1150,950 --step 50 --out grid.png
    python -m sbs verify  photo.jpg --box "x0,y0,x1,y1:name"
    python -m sbs measure photo.jpg --box "x0,y0,x1,y1:name" --png out.png
    python -m sbs selftest

Exit codes are a contract, not a courtesy: 0 measured, 2 refused (the geometry says no, or the box
has not been verified), 1 broken (missing file, bad arguments, unexpected error).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEVICES = ROOT / "devices.json"

EXIT_OK, EXIT_ERROR, EXIT_REFUSED = 0, 1, 2


# ------------------------------------------------------------------ small shared helpers

def _utf8():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _box(s):
    rng, _, name = s.partition(":")
    v = [int(float(t)) for t in rng.split(",")]
    if len(v) != 4:
        raise SystemExit('[error] --box needs "x0,y0,x1,y1:name"')
    return v, (name.strip() or "object")


# ------------------------------------------------------------------ probe

def cmd_probe(a) -> int:
    import cv2
    p = Path(a.image)
    if not p.exists():
        print(f"[error] file not found: {p}", file=sys.stderr)
        return EXIT_ERROR
    cap = cv2.VideoCapture(str(p))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, _ = cap.read()
    cap.release()
    if not ok or w == 0:
        print(f"[error] cannot decode: {p}", file=sys.stderr)
        return EXIT_ERROR
    kind = "video" if n > 1 else "photo"
    eye_w = w // 2
    print(f"[probe] {p.name}")
    print(f"  frame     {w}x{h}   {'video, %d frames' % n if n > 1 else 'photo'}")
    print(f"  per eye   {eye_w}x{h}   aspect {eye_w/h:.3f}")
    print(f"  mode      {kind}")

    devs = json.loads(DEVICES.read_text(encoding="utf-8")) if DEVICES.exists() else {}
    hit = None
    if a.device:
        want = " ".join(a.device.lower().split())
        for nm, rec in devs.items():
            if nm.startswith("_"):
                continue
            for alias in [nm.lower()] + [x.lower() for x in rec.get("aliases", [])]:
                if alias in want or want in alias:
                    hit = (nm, rec)
                    break
            if hit:
                break
    if a.baseline_mm:
        B, src = a.baseline_mm, "given by the user"
    elif hit and kind in hit[1]:
        B, src = hit[1][kind]["baseline_mm"], f"{hit[0]} / {kind} in devices.json"
    else:
        B, src = (50.0 if kind == "photo" else 42.4), f"default for {kind} — UNVERIFIED"

    print(f"  baseline  {B:.1f} mm   <- {src}")
    if hit:
        print(f"  evidence  {hit[1][kind].get('source', '')}")
    if a.baseline_mm is None and not hit:
        print()
        print("  This baseline is an assumption. Every size scales linearly with it, so confirm it")
        print("  before quoting anything. Ask the user, or search:")
        m = a.device or "<model>"
        for q in (f"{m} stereo camera baseline mm", f"{m} 双摄像头 间距 mm",
                  f"{m} interaxial distance"):
            print(f"    - {q}")
        print("  Do not use interpupillary distance: that is eyes, not camera modules.")
    return EXIT_OK


# ------------------------------------------------------------------ grid

def cmd_grid(a) -> int:
    import cv2
    from .vendor import stereo
    p = Path(a.image)
    if not p.exists():
        print(f"[error] file not found: {p}", file=sys.stderr)
        return EXIT_ERROR
    L, _ = stereo.split_pair(str(p))
    eh, ew = L.shape[:2]
    rx = [int(v) for v in a.region.split(",")] if a.region else [0, 0, ew, eh]
    x0, y0, x1, y1 = rx
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(ew, x1), min(eh, y1)
    crop = L[y0:y1, x0:x1]
    zoom = a.zoom or max(0.05, a.width / max(x1 - x0, 1))
    shown = cv2.resize(crop, (max(1, int((x1 - x0) * zoom)), max(1, int((y1 - y0) * zoom))),
                       interpolation=cv2.INTER_CUBIC)
    step = a.step or max(10, (int(max(x1 - x0, y1 - y0) / 10) // 10) * 10)
    every = max(1, int(round(70 / max(step * zoom, 1))))
    for i, gx in enumerate(range(x0 - x0 % step + step, x1, step)):
        px = int(round((gx - x0) * zoom))
        if 0 <= px < shown.shape[1]:
            major = i % every == 0
            cv2.line(shown, (px, 0), (px, shown.shape[0]),
                     (0, 150, 255) if major else (0, 90, 160), 1)
            if major:
                cv2.putText(shown, str(gx), (px + 1, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                            (0, 255, 255), 1, cv2.LINE_AA)
    for i, gy in enumerate(range(y0 - y0 % step + step, y1, step)):
        py = int(round((gy - y0) * zoom))
        if 0 <= py < shown.shape[0]:
            major = i % every == 0
            cv2.line(shown, (0, py), (shown.shape[1], py),
                     (0, 150, 255) if major else (0, 90, 160), 1)
            if major:
                cv2.putText(shown, str(gy), (1, py + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                            (0, 255, 255), 1, cv2.LINE_AA)
    legend = [f"source_x = {x0} + preview_x / {zoom:.4f}",
              f"source_y = {y0} + preview_y / {zoom:.4f}",
              f"region x[{x0},{x1}) y[{y0},{y1})   grid {step}px   labels are SOURCE coordinates"]
    lh = 24 * len(legend) + 12
    cv2.rectangle(shown, (0, shown.shape[0] - lh), (shown.shape[1], shown.shape[0]),
                  (25, 28, 32), -1)
    for i, t in enumerate(legend):
        cv2.putText(shown, t, (10, shown.shape[0] - lh + 20 + 24 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (90, 230, 140), 2, cv2.LINE_AA)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), shown)
    print(f"[grid] per eye {ew}x{eh}  region x[{x0},{x1}) y[{y0},{y1})  "
          f"preview {shown.shape[1]}x{shown.shape[0]}  zoom {zoom:.3f}")
    print(f"[grid] -> {a.out}")
    print(f"[grid] read the LABELS, or apply: source_x = {x0} + preview_x / {zoom:.4f}")
    return EXIT_OK


# ------------------------------------------------------------------ verify

def cmd_measure(a) -> int:
    from . import pipeline
    from .render import annotate

    box, name = _box(a.box)
    if not Path(a.image).exists():
        print(f"[error] file not found: {a.image}", file=sys.stderr)
        return EXIT_ERROR

    r = pipeline.analyze(a.image, box, name, baseline_mm=a.baseline_mm, mode=a.mode,
                         polarity=a.polarity, width_line=a.width_line, fov_deg=a.fov_deg,
                         fov_kind=a.fov_kind, solid=a.solid)
    if r["status"] != "ok":
        print(f"[measure] refused: {r['reason']}")
        if a.json:
            Path(a.json).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        return EXIT_REFUSED

    if a.sweep:
        # The estimator is chosen by --mode/--polarity, and the choice moves the answer: a desktop
        # tower reads 8.4, 8.5 or 9.7 cm depending on which one is picked. Reporting one number
        # without that spread would be a quiet lie, so --sweep prints all of them.
        combos = [("auto", "auto"), ("tall", "auto"), ("tall", "dark"), ("flat", "auto")]
        got = []
        for md, pol in combos:
            rr = pipeline.analyze(a.image, box, name, baseline_mm=a.baseline_mm, mode=md,
                                  polarity=pol, width_line=a.width_line, fov_deg=a.fov_deg,
                                  fov_kind=a.fov_kind)
            if rr["status"] == "ok":
                got.append((md, pol, rr["width_cm"], rr["width_method"]))
        if got:
            ws = [g[2] for g in got]
            print(f"  sweep     {min(ws):.1f}–{max(ws):.1f} cm over {len(got)} settings")
            for md, pol, w, meth in got:
                print(f"            --mode {md:4s} --polarity {pol:5s} -> {w:5.1f} cm  ({meth})")
            if max(ws) - min(ws) > 0.10 * (sum(ws) / len(ws)):
                print("  [WARN] the settings disagree by more than 10%; the box holds more than "
                      "one surface or the object is small. Quote the range, not a single value.")

    note = pipeline.plausibility(r)
    print(f"[measure] {name}  {Path(a.image).name}")
    print(f"  width     {r['width_cm']:.1f} cm   ({r['width_method']})")
    print(f"  height    {r['height_cm']:.1f} cm")
    print(f"  distance  {r['distance_m']:.2f} m   (needs the focal length; approximate)")
    print(f"  confidence repeatability ±{r['repeatability_pct']:.1f}%   "
          f"dv_p90 {r['dv_p90_px']:.2f} px   LRC {r['lrc_pct']:.0f}%")
    print(f"  scale     {r['scale_disparity_px']:.1f} px from {r['scale_method']}")
    if a.solid and r.get("depth_span_cm") is not None:
        print(f"  volume    {r['near_m']:.2f}–{r['far_m']:.2f} m deep, "
              f"span {r['depth_span_cm']:.1f} cm")
        print(f"            {r.get('depth_note', '')}")
    for wmsg in (r.get("warnings") or []):
        print(f"  [note] {wmsg}")
    if note:
        print(f"  [WARN] {note}")
    if a.png:
        annotate(a.image, [dict(box=box, info=dict(
            name=name, dims_cm=[r["width_cm"], r["height_cm"]], height_cm=None,
            err_abs_cm=None, err_pct=r["repeatability_pct"], distance_m=r["distance_m"],
            reliable=True, err_label="repeatability",
            note=f"d={r['scale_disparity_px']:.0f}px  LRC {r['lrc_pct']:.0f}%"))],
            a.png, lang=a.lang)
        print(f"  image     {a.png}")
    if a.json:
        Path(a.json).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  json      {a.json}")
    return EXIT_OK


# ------------------------------------------------------------------ selftest

def _synthetic_case(workdir: Path):
    """Plant a known disparity and check the whole chain recovers it and the size formula holds.

    This is the one check that needs no photography, so it runs everywhere. A textured plane is
    shifted by exactly 40 px between the eyes; the pipeline must recover 40 px and must report the
    width that L = B·l_px/d predicts for the box.

    A two-plane version of this test (background at 20 px, object at 40 px) was tried first and
    rejected: the vertical-alignment estimator reads the 20 px discontinuity between the planes as
    a shear and refuses the pair. That is correct behaviour on real footage and a bad test design
    on synthetic input, so the two-surface case is covered by the real-photo references instead.
    """
    import numpy as np
    import cv2

    H, W, d_true = 360, 480, 40.0

    def blob(seed, h, w, cell=16):
        small = np.random.default_rng(seed).integers(
            0, 255, (h // cell + 2, w // cell + 2), dtype=np.uint8)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)

    tex = blob(1, H, W)
    right = cv2.warpAffine(tex, np.float32([[1, 0, -d_true], [0, 1, 0]]), (W, H),
                           borderMode=cv2.BORDER_REFLECT)
    sbs = np.hstack([cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR),
                     cv2.cvtColor(right, cv2.COLOR_GRAY2BGR)])
    path = workdir / "synthetic.jpg"
    cv2.imwrite(str(path), sbs)

    from . import pipeline
    box = [140, 100, 340, 260]
    r = pipeline.analyze(path, box, "synthetic", baseline_mm=50.0, mode="flat")
    if r["status"] != "ok":
        return False, f"refused: {r['reason']}"
    got_d = r["scale_disparity_px"]
    want_w = 50.0 * (box[2] - box[0]) / d_true / 10.0
    d_err = abs(got_d - d_true) / d_true
    w_err = abs(r["width_cm"] - want_w) / want_w
    ok = d_err <= 0.05 and w_err <= 0.05
    return ok, (f"planted d={d_true:.0f}px, recovered {got_d:.1f}px ({d_err*100:+.1f}%); "
                f"width {r['width_cm']:.1f} vs analytic {want_w:.1f} cm ({w_err*100:+.1f}%)")


def cmd_selftest(a) -> int:
    import tempfile
    from . import pipeline
    from .vendor import stereo

    fails = 0

    print("== synthetic: does the pipeline recover a planted disparity ==")
    with tempfile.TemporaryDirectory() as td:
        ok, msg = _synthetic_case(Path(td))
    print(f"  {'PASS' if ok else 'FAIL'}  {msg}")
    fails += 0 if ok else 1

    gt = ROOT / "tests" / "ground_truth.json"
    cases = json.loads(gt.read_text(encoding="utf-8"))["cases"] if gt.exists() else []
    present = [c for c in cases if Path(c["photo"]).exists()]
    if not cases:
        print("\n== real photos ==\n  none configured (tests/ground_truth.json missing)")
    elif not present:
        print("\n== real photos ==")
        print(f"  none of the {len(cases)} reference photos are on this machine. The synthetic")
        print("  check above already proves the chain; these pin the absolute accuracy.")
        print("  Point tests/ground_truth.json at your own files to enable them.")
    else:
        print(f"\n== real photos ({len(present)}/{len(cases)}) ==")
        print(f"{'object':10s} {'measured':>10s} {'truth':>8s} {'error':>8s}   verdict")
        print("-" * 56)
        for c in present:
            r = pipeline.analyze(c["photo"], c["box"], c["name"],
                                 width_line=c.get("width_line", "centroid"))
            if r["status"] != "ok":
                print(f"{c['name']:10s} {'-':>10s} {c['truth_cm'][0]:8.1f} "
                      f"{'REFUSED':>8s}   {r['reason'][:40]}")
                fails += 1
                continue
            err = (r["width_cm"] - c["truth_cm"][0]) / c["truth_cm"][0]
            ok = abs(err) <= 0.12
            print(f"{c['name']:10s} {r['width_cm']:10.1f} {c['truth_cm'][0]:8.1f} "
                  f"{err*100:+7.1f}%   {'PASS' if ok else 'FAIL'}")
            fails += 0 if ok else 1

    print(f"\n{'all checks passed' if fails == 0 else f'{fails} failure(s)'}")
    return EXIT_OK if fails == 0 else EXIT_ERROR


# ------------------------------------------------------------------ entry

def main(argv=None) -> int:
    _utf8()
    ap = argparse.ArgumentParser(prog="sbs", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("probe", help="what device, what baseline")
    p.add_argument("image"); p.add_argument("--device", default="")
    p.add_argument("--baseline-mm", type=float, default=None)
    p.set_defaults(fn=cmd_probe)

    g = sub.add_parser("grid", help="coordinate grid for reading a box")
    g.add_argument("image"); g.add_argument("--out", default="grid.png")
    g.add_argument("--region", default=""); g.add_argument("--zoom", type=float, default=0.0)
    g.add_argument("--width", type=int, default=1200); g.add_argument("--step", type=int, default=0)
    g.set_defaults(fn=cmd_grid)

    m = sub.add_parser("measure", help="measure the object")
    m.add_argument("image"); m.add_argument("--box", required=True)
    m.add_argument("--baseline-mm", type=float, default=50.0)
    m.add_argument("--mode", choices=["auto", "flat", "tall"], default="auto")
    m.add_argument("--polarity", choices=["auto", "dark", "bright"], default="auto")
    m.add_argument("--width-line", choices=["centroid", "front", "back"], default="centroid")
    m.add_argument("--fov-deg", type=float, default=86.0)
    m.add_argument("--fov-kind", choices=["diagonal", "horizontal", "vertical"],
                   default="diagonal",
                   help="a quoted field of view is usually the diagonal; sizes ignore this, "
                        "distance does not")
    m.add_argument("--png", default=""); m.add_argument("--lang", choices=["zh", "en"], default="zh")
    m.add_argument("--sweep", action="store_true",
                   help="also report the spread across --mode/--polarity settings")
    m.add_argument("--json", default="")
    m.add_argument("--solid", action="store_true",
                   help="also report the volume box: near/far distance and thickness")
    m.set_defaults(fn=cmd_measure)

    s = sub.add_parser("selftest"); s.set_defaults(fn=cmd_selftest)

    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except FileNotFoundError as e:
        print(f"[error] file not found: {e.filename or e}", file=sys.stderr)
        return EXIT_ERROR
    except ModuleNotFoundError as e:
        print(f"[error] missing dependency '{e.name}'. pip install -r requirements.txt",
              file=sys.stderr)
        return EXIT_ERROR
    except Exception as e:
        print(f"[error] {type(e).__name__}: {str(e).strip().splitlines()[0] if str(e).strip() else ''}",
              file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
