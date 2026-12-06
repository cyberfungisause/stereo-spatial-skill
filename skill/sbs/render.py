"""Draw the measurement onto the picture.

Deliberately thin: the drawing itself is the vendored illustrator, which already handles CJK fonts
and falls back to English instead of printing tofu. What this module adds is the rule that the
label may only show the measured number -- never a box-ratio estimate.
"""

from __future__ import annotations

from pathlib import Path

from .vendor import draw as _draw


def annotate(image, items, out_path, lang="zh", minimal=True):
    """Render boxes and their measured sizes onto the left eye of `image`.

    `items` is a list of `dict(box=[x0,y0,x1,y1], info=...)` where `info` carries the measured
    width/height. Nothing here computes a size; it only draws what it is given.
    """
    from .vendor import stereo
    L, _ = stereo.split_pair(str(image))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    _draw.draw(L, items, str(out), lang=lang, minimal=minimal)
    return out
