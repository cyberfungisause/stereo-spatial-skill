---
name: sbs-measure
description: Measure real-world size and distance from a side-by-side stereo photo (any SBS JPEG/MP4, e.g. Xreal Beam Pro). Use when someone asks how big an object is in a stereo pair, wants centimetres rather than pixels, or needs to know whether a number is trustworthy.
---

# Measuring size from a stereo pair

One formula does all the work:

```
size_cm = baseline_mm · pixels / disparity_px / 10        L = B · l_px / d
distance_m = f · B / d          where f = (eye_width / 2) / tan(fov / 2)
```

`l_px` is the object's width in the image, `d` is its disparity — how far its pixels sit apart
between the two eyes. **Sizes need no focal length.** Only distance does.

The hard part is not the arithmetic. It is knowing whether `d` belongs to the object at all, and
whether the two numbers feeding it describe the same surface. Almost everything below is about
refusing to answer when they do not.

---

## Workflow: three steps, one of them is your eyes

### ⓿ Probe the file: which device, which baseline

```bash
python -m sbs probe photo.jpg --device "Xreal Beam Pro"
```

Prints the per-eye resolution, the capture mode, and the baseline it will use **with its source**.
If the baseline is an assumption it says so.

**Ask the user for the device and baseline immediately, and start searching at the same time.**
Every size scales linearly with the baseline. Never use interpupillary distance — that is human
eyes, not camera modules.

### ① Read the box off a coordinate grid

```bash
python -m sbs grid photo.jpg --region 600,150,1150,950 --step 50 --out grid.png
```

The corner legend prints the exact mapping:

```
source_x = 600 + preview_x / 1.5000
```

**Read the labelled gridlines, or apply that formula. Never read a preview pixel position as if it
were a source coordinate.**

Box the object's **silhouette** — everything visible, including parts at a different depth. Boxing
only the front face of something seen at an angle measures the foreshortened face.

### ② Measure, then look at the picture

```bash
python -m sbs measure photo.jpg --box "620,218,1030,867:chair" --png out.png
```

No gate, no receipt. The number comes out. **The box is yours, and so is whether it is right.**

**The tool cannot tell you that you boxed the wrong thing.** A box tight around a desktop tower's
front bezel passes every internal check and reports half its width. So open the PNG and confirm the
green box encloses the whole object. This is not optional advice: in a 15-object batch, every wrong
number was caught by looking and none by the numbers.

Add `--solid` for a volume box, and `--sweep` to see how much the answer moves across estimator
settings.

### ③ Report

Quote `width_cm` and `height_cm`, say which baseline they assume, and say whether you checked the
box by eye.

## Output fields: which number may be quoted

| field | meaning | quotable |
|---|---|---|
| `width_cm`, `height_cm` | the measurement | **yes** |
| `width_method` | `mask_integration` / `silhouette_3d` / `box_ratio` | names the algorithm |
| `repeatability_pct` | spread of twelve template matches | yes — the confidence |
| `scale_disparity_px` | the `d` actually used | yes — check the arithmetic by hand |
| `lrc_pct`, `dv_p90_px` | match quality | yes — the reason a refusal happened |
| `distance_m` | camera to object | approximately; needs the focal length |
| `*_diagnostic` | plausibility cues, box ratios | **never** |

Rule: anything with `_diagnostic` in the name is a sanity cue. `width_cm` / `height_cm` are the
measurement.

---

## Exit codes

| code | meaning |
|---|---|
| 0 | measured |
| 2 | refused: the disparity in this box cannot produce a size |
| 1 | broken: missing file, bad arguments, unexpected error |

`2` means the pixels in that box carry no usable disparity — a blank wall, a mirror, or an object
too small to match. Retrying with flags will not change it; move the box or the camera.

---

## What this cannot do

- **Thickness from one view.** Depth spread measures tilt, not thickness. Measure the object along
  the axis you can see.
- **Textureless or mirror-like surfaces.** A black glass panel gives no matchable pixels. Neither
  does a blank wall. Refused by LRC.
- **Foreshortened faces.** A 600 mm cabinet seen at 30° projects a 780 mm silhouette. The number is
  the projection, not the panel. Boxing the whole silhouette is still the right choice — just
  report it as a silhouette.
- **Objects smaller than ~150 px.** Disparity quantisation dominates below that.
- **A wrong baseline.** Nothing downstream can detect it. Every number shrinks or grows together.

---

## Known-good accuracy

Measured from hand boxes on well-lit objects, against a ruler, with a verified baseline:

| object | measured | truth | error |
|---|---|---|---|
| keyboard | 44.9 | 44.0 | +2.0% |
| laptop | 32.8 | 32.1 | +2.3% |
| monitor | 51.2 | 52.7 | −2.8% |

Self-test: `python -m sbs selftest` — recovers a planted 40 px disparity exactly, then re-checks
the three objects above.
