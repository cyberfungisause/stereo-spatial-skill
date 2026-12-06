"""Draw measurement boxes on a frame in a way a person can actually read.

OpenCV's Hershey fonts cannot render Chinese, and the label that was there before ("Z 3.11 m
+/-7.4 cm") made the reader do arithmetic. This module draws with PIL and a CJK font instead, and
states three things per box: what it is, its three dimensions in centimetres, and how much those
centimetres are worth -- as a percentage.

The percentage is the honest number. At 3.1 m the stereo depth carries +-7.4 cm, so a 39 cm object
is known only to about +-38%. Printing "39 cm" alone would imply a precision that is not there.

    python tools/annotate_boxes.py --frame 950 --out out/_label_test.png
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ZH = {
    "laptop": "笔记本", "chair": "椅子", "bag": "背包", "backpack": "背包",
    "table": "桌子", "desk": "桌子", "door": "门", "bottle": "瓶子", "phone": "手机",
    "cup": "杯子", "human body": "人", "wall": "墙", "floor": "地面",
}

# Labels a reader sees. Kept as data so the same drawing code serves both languages instead of
# growing a second branch for every string.
LABELS = {
    "zh": dict(size="尺寸", projected="投影", height="高", obb="(定向包围盒，按大小排序)",
               distance="距离", err_default="测量误差", repeatability="重复性",
               reliable="可靠", unreliable="不可靠：", smaller="尺寸小于误差",
               object="物体", scale_bar="50 cm"),
    "en": dict(size="Size", projected="Projected", height="Height", obb="(OBB, sorted by size)",
               distance="dist", err_default="error", repeatable="repeatability",
               repeatability="repeatability", reliable="reliable", unreliable="Unreliable: ",
               smaller="smaller than its error", object="object", scale_bar="50 cm"),
}

# Object names, so an English sheet does not fall back to Chinese mid-sentence.
NAME_EN = {
    "鼠标": "mouse", "键盘": "keyboard", "显示器": "monitor", "笔记本": "laptop",
    "笔记本屏幕": "laptop screen", "平板": "tablet", "手机": "phone", "水瓶": "bottle",
    "机柜": "cabinet", "电脑主机": "desktop tower", "椅子": "chair", "背包": "backpack",
    "小风扇": "fan", "风扇": "fan", "杯垫": "coaster", "纸箱": "cardboard box",
    "LOOKWAY箱": "LOOKWAY pack", "物体": "object",
}


def localize_name(name: str, lang: str = "zh") -> str:
    if lang != "en":
        return ZH.get((name or "").strip().lower(), name or "物体")
    key = (name or "").strip()
    if key in NAME_EN:
        return NAME_EN[key]
    if key.lower() in NAME_EN:
        return NAME_EN[key.lower()]
    # already looks like English
    if key and all(ord(c) < 128 for c in key):
        return key
    return NAME_EN.get(key, key or "object")

FONT_CANDIDATES = [
    # Windows
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    # Linux, in rough order of how often a container has them
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    # no CJK glyphs, but better than PIL's bitmap default when nothing else exists
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]

FONT_CACHE = {}


def _font(size):
    from PIL import ImageFont
    if size in FONT_CACHE:
        return FONT_CACHE[size]
    font = None
    for p in FONT_CANDIDATES:
        try:
            if Path(p).exists():
                font = ImageFont.truetype(p, size)
                break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()
    FONT_CACHE[size] = font
    return font


def _has_cjk(font) -> bool:
    """Does this face actually contain a CJK glyph?

    A font without the glyph silently renders tofu, which looks like a broken tool rather than a
    missing font -- and headless Linux agents usually have no CJK face at all. Comparing the mask
    of a real glyph against one from a private-use area detects that instead of guessing from the
    file name.
    """
    try:
        import numpy as np
        a = np.asarray(font.getmask("中"))
        b = np.asarray(font.getmask("\ue000"))
        return a.shape != b.shape or not np.array_equal(a, b)
    except Exception:
        return False


def can_render_cjk() -> bool:
    return _has_cjk(_font(28))


def zh_name(label: str) -> str:
    k = (label or "").strip().lower()
    return ZH.get(k, label or "物体")


def describe(measure: dict, label: str) -> dict:
    """Everything the label needs, computed from one measurement."""
    e = measure["extents_m"]
    sig2 = measure.get("uncertainty_m")
    if sig2 is None:
        sig2 = 2 * measure.get("sigma_z_m", 0.0)
    longest = max(e[0], 1e-6)
    rel = sig2 / longest
    return dict(
        name=zh_name(label),
        dims_cm=[round(v * 100, 1) for v in e],
        height_cm=round(measure["height_m"] * 100, 1) if measure.get("height_m") else None,
        err_abs_cm=round(sig2 * 100, 1),
        err_pct=round(rel * 100, 1),
        distance_m=round(measure.get("distance_m", 0.0), 2),
        reliable=bool(measure.get("reliable", True)),
        coverage=measure.get("coverage"),
    )


def draw(img_bgr, items, out_path, scale_bar=True, lang="zh", minimal=False):
    """items: list of dicts with box=[x0,y0,x1,y1] and a measurement dict."""
    import numpy as np
    from PIL import Image, ImageDraw

    L = LABELS.get(lang, LABELS["zh"])
    if lang == "zh" and not can_render_cjk():
        # a Chinese label the installed font cannot draw is worse than an English one it can
        lang = "en"
        L = LABELS["en"]
        print("[annotate] 本机没有中文字体，标注自动降级为英文 "
              "(no CJK font found; labels fall back to English)", flush=True)
    pil = Image.fromarray(img_bgr[:, :, ::-1])
    d = ImageDraw.Draw(pil)
    f_title = _font(34)
    f_body = _font(28)
    W, H = pil.size
    placed = []          # panels already drawn, so the next one can avoid them

    def overlaps(r):
        for q in placed:
            if not (r[2] <= q[0] or r[0] >= q[2] or r[3] <= q[1] or r[1] >= q[3]):
                return True
        return False

    for it in items:
        x0, y0, x1, y1 = [int(v) for v in it["box"]]
        info = it["info"]
        green = (76, 200, 90)
        amber = (245, 158, 60)
        col = green if info["reliable"] else amber

        d.rectangle([x0, y0, x1, y1], outline=col, width=4)

        dims = info["dims_cm"]
        if minimal:
            # Three lines and nothing else: what it is, how big it is, and one integer percentage.
            # Every other number this tool knows -- disparity, left-right consistency, distance,
            # which estimator ran -- is diagnostic, and putting it on the picture buries the answer.
            # The percentage is clamped to at least 1 so the label can never claim perfection.
            lines = [localize_name(info["name"], lang)]
            if len(dims) >= 3:
                lines.append(f"{dims[0]:.0f}×{dims[1]:.0f}×{dims[2]:.0f} cm")
            elif len(dims) >= 2:
                lines.append(f"{dims[0]:.0f}×{dims[1]:.0f} cm")
            elif dims:
                lines.append(f"{dims[0]:.0f} cm")
            if info.get("err_pct") is not None:
                lines.append(f"±{max(1, int(round(info['err_pct'])))}%")
            info = dict(info, err_pct=None)
            dims = []
        else:
            lines = [localize_name(info["name"], lang)]
        if not minimal and len(dims) >= 3:
            lines.append(f"{L['size']} {dims[0]:.0f}×{dims[1]:.0f}×{dims[2]:.0f} cm")
        elif not minimal and len(dims) == 2:
            lines.append(f"{L['projected']} {dims[0]:.0f}×{dims[1]:.0f} cm")
        elif not minimal and dims:
            lines.append(f"{L['size']} {dims[0]:.0f} cm")
        # the depth error bar is absolute and applies to every axis; the percentage is relative to
        # the longest one, so it must not be printed next to the height as if it were its own
        abs_cm = info.get("err_abs_cm")
        if info.get("height_cm"):
            h = f"{L['height']} {info['height_cm']:.0f} cm"
            lines.append(h + (f"  ±{abs_cm:.0f} cm" if abs_cm else ""))
        elif len(dims) >= 3:
            # a 3D box whose height could not be taken along gravity
            lines.append(L["obb"])
        if not minimal and info.get("err_pct") is not None:
            # one decimal when the number is small: "±0%" would read as "perfectly accurate"
            e = info["err_pct"]
            # the caller says which quantity this is: repeatability is a confidence, not an accuracy
            lab = info.get("err_label", L["err_default"])
            if lang == "en":
                lab = {"重复性": "repeatability", "测量误差": "error",
                       "重复": "repeatability"}.get(lab, lab)
            tail = f"{lab} ±{e:.0f}%" if e >= 1 else f"{lab} ±{e:.1f}%"
            if info.get("distance_m"):
                tail += f"   {L['distance']} {info['distance_m']:.1f} m"
            lines.append(tail)
        if not minimal and info.get("note"):
            # what the number was checked against -- the part that actually matters
            lines.append(info["note"])
        if not minimal and not info["reliable"]:
            # say WHY it is untrusted; "smaller than its error" is only one of several reasons
            lines.append(L["unreliable"] + (info.get("unreliable_reason") or L["smaller"]))

        # measure the text block so the panel never leaves the frame
        widths, heights = [], []
        for i, s in enumerate(lines):
            bb = d.textbbox((0, 0), s, font=f_title if i == 0 else f_body)
            widths.append(bb[2] - bb[0])
            heights.append(bb[3] - bb[1])
        pad = 8
        bw = max(widths) + pad * 2
        bh = sum(heights) + 8 * (len(lines) - 1) + pad * 2
        # try above, below, then to the right and left; take the first slot that hits nothing
        cands = [(x0, y0 - bh - 6), (x0, y1 + 6), (x1 + 8, y0), (x0 - bw - 8, y0),
                 (x0, y0 - 2 * bh - 12), (x0, y1 + bh + 12)]
        bx = by = None
        for cx, cy in cands:
            cx = min(max(4, cx), W - bw - 4)
            cy = min(max(4, cy), H - bh - 4)
            if not overlaps((cx, cy, cx + bw, cy + bh)):
                bx, by = cx, cy
                break
        if bx is None:                      # everything collides: stack under the box anyway
            bx = min(max(4, x0), W - bw - 4)
            by = min(max(4, y0 - bh - 6), H - bh - 4)
        placed.append((bx, by, bx + bw, by + bh))

        d.rectangle([bx, by, bx + bw, by + bh], fill=(18, 22, 26))
        d.rectangle([bx, by, bx + bw, by + bh], outline=col, width=2)
        yy = by + pad
        for i, s in enumerate(lines):
            f = f_title if i == 0 else f_body
            c = col if i == 0 else (238, 240, 242)
            if s.startswith(L["unreliable"]):
                c = amber
            d.text((bx + pad, yy), s, font=f, fill=c)
            yy += heights[i] + 8

    if scale_bar and not minimal:
        # a 50 cm bar drawn at the depth of the frame's median object, so the picture has a scale
        try:
            zm = float(np.median([it["info"]["distance_m"] for it in items])) if items else 0
            K = json.loads((ROOT / "out" / "_cam.json").read_text(encoding="utf-8"))
            if zm > 0:
                px = K["fx"] * 0.5 / zm
                if 40 < px < W * 0.6:
                    bx0, by0 = 40, H - 60
                    d.line([bx0, by0, bx0 + px, by0], fill=(255, 255, 255), width=5)
                    d.line([bx0, by0 - 10, bx0, by0 + 10], fill=(255, 255, 255), width=5)
                    d.line([bx0 + px, by0 - 10, bx0 + px, by0 + 10], fill=(255, 255, 255), width=5)
                    d.text((bx0, by0 - 46), L["scale_bar"], font=f_body, fill=(255, 255, 255),
                           stroke_width=2, stroke_fill=(0, 0, 0))
        except Exception:
            pass

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    pil.save(out_path)
    return out_path


# ---------------------------------------------------------------------- deprecated entry point
#
# This CLI predates scripts/measure.py and duplicates what it does, less well: it predates
# the verification gate, the provenance fields and the exit-code contract. It refuses to run so
# that nobody gets a number from a code path that is no longer maintained.
def main() -> int:  # noqa: F811  (kept only to answer --help politely)
    import sys as _sys
    print("[deprecated] annotate_boxes.py 的命令行入口已废弃，请改用 measure：", file=_sys.stderr)
    print("    python scripts/measure.py --help", file=_sys.stderr)
    return 2
