"""
stitch_engine.py

Core image-stitching logic for long/scrolling screenshots.

This version uses ONLY the Python standard library - no opencv, numpy or
natsort. It reads/writes 8-bit PNG (and 24/32-bit uncompressed BMP) itself
(see imaging.py) and finds overlaps with a lightweight row-signature search
instead of cv2.matchTemplate.

Why this approach instead of classic panorama stitching (SIFT/RANSAC)?
Scrolling screenshots are pixel-aligned - there's no rotation, scale change
or perspective shift between shots, only a vertical translation (and
sometimes zero overlap if the user scrolled a full page). So instead of a
general-purpose feature matcher we:

  1. Reduce every row to a single brightness value (a "row signature"),
     sampling a handful of columns per row. This turns overlap search into
     a cheap 1-D comparison instead of a 2-D pixel search.
  2. Use that signature to find candidate vertical offsets where the top of
     the next screenshot lines up with the bottom of the previous one.
  3. Confirm/rank every plausible candidate with a real pixel-difference
     check (sampled across the full width) and keep the *best* (lowest
     error) one rather than the first one that merely looks plausible.
     This matters for code/text screenshots, where repeated indentation or
     syntax can make a wrong offset look deceptively good.
"""

from __future__ import annotations

import os
import re
import glob
import statistics
from dataclasses import dataclass
from typing import Callable, Optional

from imaging import Image

SUPPORTED_EXTS = (".png", ".bmp")

ProgressCB = Optional[Callable[[str], None]]


@dataclass
class StitchConfig:
    RowSamples: int = 64
    MinOverlapPixels: int = 15
    MaxAvgError: float = 6.0
    MaxOverlapSearchPixels: int = 0          # 0 = search the whole image height
    MaxOutputHeightPixels: int = 18000
    SortMode: str = "Name"                   # "Name" or "Date"
    MinConfidence: float = 0.55              # coarse row-signature match filter (0-1 like)
    FeatherPixels: int = 6                   # seam blend width in px
    SideMarginPercent: float = 0.03          # ignore scrollbars / edge chrome when matching
    MaxDiffPixelFraction: float = 0.12       # max share of pixels allowed to differ substantially
    MaxOverlapFraction: float = 0.96         # safety cap: an accepted overlap may never consume
                                              # more than this fraction of either image's height.
    DuplicateFrameMaxAvgError: float = 0.5   # whole-image duplicate-capture detector
    AmbiguityMinRatio: float = 2.0           # a genuinely different candidate offset must have at
                                              # least this many times the winning candidate's pixel
                                              # error (or +2.0 absolute, whichever is stricter) or the
                                              # match is treated as ambiguous and rejected.
    OverlapSharpnessRatio: float = 0.4       # kept for stitch_config.json compatibility with older
                                              # versions of this tool; unused by this engine.
    LastSourceFolder: str = ""
    LastOutputFolder: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "StitchConfig":
        known = {f: d[f] for f in cls.__dataclass_fields__ if f in d}
        return cls(**known)

    def to_dict(self) -> dict:
        return {f: getattr(self, f) for f in self.__dataclass_fields__}


# ============================================================ file listing

_NUM_RE = re.compile(r"(\d+)")


def _natural_key(path: str):
    """Sort key so 'shot2.png' sorts before 'shot10.png' - no natsort needed."""
    name = os.path.basename(path)
    parts = _NUM_RE.split(name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def list_images(folder: str, sort_mode: str = "Name") -> list[str]:
    files = [
        p for p in glob.glob(os.path.join(folder, "*"))
        if os.path.splitext(p)[1].lower() in SUPPORTED_EXTS
    ]
    if sort_mode == "Date":
        files.sort(key=lambda p: os.path.getmtime(p))
    else:
        files.sort(key=_natural_key)
    return files


# ========================================================== row signatures

def _row_signature(img: Image, x0: int, x1: int, target_samples: int = 64) -> list[float]:
    """One brightness value per row, sampled at a handful of columns."""
    w = max(1, x1 - x0)
    step = max(1, w // target_samples)
    data = img.data
    width = img.width
    sig = [0.0] * img.height
    for y in range(img.height):
        row_off = y * width * 3 + x0 * 3
        total = 0
        cnt = 0
        x = 0
        while x < w:
            o = row_off + x * 3
            total += data[o] + data[o + 1] + data[o + 2]
            cnt += 1
            x += step
        sig[y] = (total / (cnt * 3)) if cnt else 0.0
    return sig


def _pick_template_len(sig: list[float], row_samples: int, min_std: float = 4.0,
                        max_rows: int = 400) -> int:
    """
    Grow the matching template downward if the first rows are nearly blank
    (a toolbar, empty line, solid background) and therefore uninformative.
    """
    h = len(sig)
    end = min(row_samples, h)
    while end < min(h, max_rows):
        band = sig[0:end]
        std = statistics.pstdev(band) if len(band) > 1 else 0.0
        if std >= min_std:
            break
        end = min(end + row_samples, h, max_rows)
    return max(end, min(4, h))


def _whole_image_diff(a: Image, b: Image, x0: int, x1: int, col_step: int) -> float:
    """Average per-channel absolute pixel difference between two same-sized images."""
    total = 0
    count = 0
    adata, bdata = a.data, b.data
    width = a.width
    for y in range(a.height):
        row_off = y * width * 3
        x = x0
        while x < x1:
            o = row_off + x * 3
            total += abs(adata[o] - bdata[o]) + abs(adata[o + 1] - bdata[o + 1]) + \
                abs(adata[o + 2] - bdata[o + 2])
            count += 3
            x += col_step
    return total / count if count else 999.0


def _verify_overlap(prev_img: Image, next_img: Image, x0: int, x1: int,
                     prev_h: int, overlap_px: int) -> tuple[float, float]:
    """Real pixel-difference check over the full (sampled) width of the overlap band."""
    w = x1 - x0
    col_step = max(1, w // 150)
    total = 0
    over_40 = 0
    count = 0
    prev_data = prev_img.data
    next_data = next_img.data
    prev_width = prev_img.width
    next_width = next_img.width
    for r in range(overlap_px):
        prev_row_off = (prev_h - overlap_px + r) * prev_width * 3
        next_row_off = r * next_width * 3
        x = x0
        while x < x1:
            po = prev_row_off + x * 3
            no = next_row_off + x * 3
            for c in range(3):
                d = abs(prev_data[po + c] - next_data[no + c])
                total += d
                if d > 40:
                    over_40 += 1
                count += 1
            x += col_step
    if count == 0:
        return 999.0, 1.0
    return total / count, over_40 / count


def _detect_overlap_attempt(prev_sig: list[float], next_sig: list[float],
                             prev_img: Image, next_img: Image, x0: int, x1: int,
                             row_samples_target: int, cfg: "StitchConfig"):
    prev_h, next_h = len(prev_sig), len(next_sig)

    template_len = _pick_template_len(next_sig, row_samples_target)
    if template_len < 4:
        return 0, 0.0, 999.0, 0.0
    template = next_sig[0:template_len]

    search_max = cfg.MaxOverlapSearchPixels if cfg.MaxOverlapSearchPixels > 0 else prev_h
    search_max = min(search_max, prev_h)
    search_start = max(0, prev_h - search_max)

    if prev_h - search_start <= template_len:
        return 0, 0.0, 999.0, 0.0

    max_allowed_overlap = int(min(prev_h, next_h) * cfg.MaxOverlapFraction)

    # Score every valid offset against the template (row-signature SAD).
    candidates: list[tuple[float, int]] = []  # (sad, overlap_px)
    max_idx = prev_h - template_len
    for idx in range(search_start, max_idx + 1):
        sad = 0.0
        for i in range(template_len):
            sad += abs(prev_sig[idx + i] - template[i])
        overlap_px = prev_h - idx
        if overlap_px < cfg.MinOverlapPixels or overlap_px > next_h:
            continue
        if overlap_px > max_allowed_overlap:
            continue
        candidates.append((sad, overlap_px))

    if not candidates:
        return 0, 0.0, 999.0, 0.0

    candidates.sort(key=lambda t: t[0])
    best_sad = candidates[0][0]
    best_possible_score = max(0.0, 1.0 - (best_sad / template_len) / 255.0)
    if best_possible_score < cfg.MinConfidence:
        return 0, best_possible_score, 999.0, best_possible_score

    distinct_radius = max(cfg.MinOverlapPixels, template_len)
    checked: list[int] = []
    evaluated: list[tuple[float, int, float]] = []  # (avg_error, overlap_px, diff_fraction)

    for sad, overlap_px in candidates:
        if any(abs(overlap_px - c) < max(4, template_len // 4) for c in checked):
            continue
        checked.append(overlap_px)
        avg_error, diff_fraction = _verify_overlap(prev_img, next_img, x0, x1, prev_h, overlap_px)
        evaluated.append((avg_error, overlap_px, diff_fraction))
        if len(checked) >= 15:
            break

    if not evaluated:
        return 0, best_possible_score, 999.0, best_possible_score

    evaluated.sort(key=lambda t: t[0])
    best_error, best_overlap, best_diff_fraction = evaluated[0]

    # Ambiguity check: a genuine seam should be an isolated minimum. If a
    # distinct offset scores nearly as well, refuse to pick (repetitive
    # content like lists/tables/code often produces several similarly-good
    # offsets) and fall back to stacking, which never loses content.
    second_best_error = None
    for err, ov, _df in evaluated[1:]:
        if abs(ov - best_overlap) >= distinct_radius:
            second_best_error = err
            break
    if second_best_error is not None:
        if second_best_error < max(best_error * cfg.AmbiguityMinRatio, best_error + 2.0):
            return 0, best_possible_score, 999.0, best_possible_score

    if best_error <= cfg.MaxAvgError and best_diff_fraction <= cfg.MaxDiffPixelFraction:
        confidence = max(0.0, 1.0 - best_error / 255.0)
        return best_overlap, confidence, best_error, best_possible_score

    return 0, best_possible_score, 999.0, best_possible_score


def detect_overlap(prev_img: Image, next_img: Image, cfg: "StitchConfig"):
    """
    Find how many rows at the bottom of prev_img duplicate the top of
    next_img. Returns (overlap_px, confidence, avg_error).
    overlap_px == 0 means "no reliable overlap found".

    prev_img should be just the trailing slice of the accumulated sheet that
    corresponds to the previous single screenshot's actual contribution to
    the canvas (see stitch_folder) - not the whole growing canvas.
    """
    prev_w = prev_img.width
    margin = int(prev_w * cfg.SideMarginPercent)
    x0, x1 = margin, max(margin + 1, prev_w - margin)

    prev_sig = _row_signature(prev_img, x0, x1)
    next_sig = _row_signature(next_img, x0, x1)

    cap = max(cfg.RowSamples, min(next_img.height, prev_img.height, 400))
    tried_sizes = sorted(set(
        s for s in (cfg.RowSamples, cfg.RowSamples * 2, cfg.RowSamples * 4)
        if s <= cap
    )) or [cap]

    best_fallback_conf = 0.0
    for attempt, size in enumerate(tried_sizes):
        overlap_px, confidence, avg_error, best_seen = _detect_overlap_attempt(
            prev_sig, next_sig, prev_img, next_img, x0, x1, size, cfg
        )
        if overlap_px > 0:
            return overlap_px, confidence, avg_error
        if attempt == 0:
            best_fallback_conf = best_seen

    return 0, best_fallback_conf, 999.0


def _feather_blend(prev_img: Image, next_img: Image, overlap_px: int, feather: int) -> Image:
    """
    Crop the duplicated rows from next_img and, for a few pixels right at the
    seam, linearly cross-fade prev's tail into next's head to hide any 1-2px
    misalignment or compression noise. Returns the piece to append below
    prev_img (caller vstacks this onto prev with the overlap already removed).
    """
    feather = max(0, min(feather, overlap_px, next_img.height - 1))
    cropped = next_img.crop_rows(overlap_px, next_img.height)

    if feather == 0:
        return cropped

    width = prev_img.width
    prev_h = prev_img.height
    prev_data = prev_img.data
    next_data = next_img.data

    blended = bytearray(width * feather * 3)
    for r in range(feather):
        alpha = r / max(1, feather - 1) if feather > 1 else 1.0
        prev_off = (prev_h - feather + r) * width * 3
        next_off = (overlap_px - feather + r) * width * 3
        out_off = r * width * 3
        for i in range(width * 3):
            pv = prev_data[prev_off + i]
            nv = next_data[next_off + i]
            blended[out_off + i] = int(pv * (1 - alpha) + nv * alpha)

    blended_img = Image(width, feather, blended)
    return Image.vstack([blended_img, cropped])


def stitch_folder(
    source_folder: str,
    output_folder: str,
    cfg: StitchConfig,
    log: ProgressCB = None,
    stop_flag: Optional[Callable[[], bool]] = None,
) -> list[str]:
    """
    Stitch every screenshot in source_folder into one or more long images in
    output_folder, splitting whenever MaxOutputHeightPixels would be
    exceeded. Returns the list of output file paths written.
    """
    def _log(msg: str):
        if log:
            log(msg)

    os.makedirs(output_folder, exist_ok=True)
    files = list_images(source_folder, cfg.SortMode)
    if not files:
        _log("No supported images found in source folder (PNG or BMP only).")
        return []

    _log(f"Found {len(files)} images. Sort mode: {cfg.SortMode}")

    outputs: list[str] = []
    canvas: Optional[Image] = None

    # How far back into the canvas the next overlap search is allowed to
    # look - bounded by the raw height of the most recently processed
    # screenshot (see original design notes: an overlap between two
    # adjacent screenshots can never be taller than either one of them).
    last_raw_height = 0
    last_raw_img: Optional[Image] = None
    part_index = 1

    def flush_canvas():
        nonlocal canvas, part_index
        if canvas is None:
            return
        out_path = os.path.join(output_folder, f"Stitched_{part_index:03d}.png")
        canvas.save_png(out_path)
        outputs.append(out_path)
        _log(f"Saved {out_path}  ({canvas.width}x{canvas.height}px)")
        part_index += 1
        canvas = None

    for i, path in enumerate(files):
        if stop_flag and stop_flag():
            _log("Stopped by user.")
            break

        name = os.path.basename(path)
        img = Image.load(path)

        if canvas is None:
            canvas = img
            last_raw_height = img.height
            last_raw_img = img
            _log(f"[{i + 1}/{len(files)}] {name} -> start of new sheet")
            continue

        if img.width != canvas.width:
            img = img.resized_to_width(canvas.width)

        # Accidental duplicate capture: if this image is essentially
        # pixel-identical to the previous one, skip it outright.
        if last_raw_img is not None and img.width == last_raw_img.width and img.height == last_raw_img.height:
            margin = int(img.width * cfg.SideMarginPercent)
            x0, x1 = margin, max(margin + 1, img.width - margin)
            col_step = max(1, (x1 - x0) // 150)
            dup_error = _whole_image_diff(img, last_raw_img, x0, x1, col_step)
            if dup_error <= cfg.DuplicateFrameMaxAvgError:
                _log(f"[{i + 1}/{len(files)}] {name} -> duplicate of previous screenshot, skipped")
                continue

        search_bound = last_raw_height
        if cfg.MaxOverlapSearchPixels > 0:
            search_bound = min(search_bound, cfg.MaxOverlapSearchPixels)
        search_bound = min(search_bound, canvas.height)
        prev_search_slice = canvas.crop_rows(canvas.height - search_bound, canvas.height)

        overlap_px, confidence, avg_error = detect_overlap(prev_search_slice, img, cfg)

        if overlap_px > 0:
            piece = _feather_blend(prev_search_slice, img, overlap_px, cfg.FeatherPixels)
            trim = min(cfg.FeatherPixels, overlap_px, canvas.height)
            base = canvas.crop_rows(0, canvas.height - trim) if trim > 0 else canvas
            new_height = base.height + piece.height
            _log(
                f"[{i + 1}/{len(files)}] {name} -> overlap {overlap_px}px "
                f"(confidence {confidence:.2f}, avg diff {avg_error:.1f})"
            )
        else:
            piece = img
            base = canvas
            new_height = base.height + piece.height
            _log(f"[{i + 1}/{len(files)}] {name} -> no overlap detected, stacked directly")

        if new_height > cfg.MaxOutputHeightPixels and canvas.height > 0:
            flush_canvas()
            canvas = img
            last_raw_height = img.height
            last_raw_img = img
            continue

        canvas = Image.vstack([base, piece])
        last_raw_height = img.height
        last_raw_img = img

    flush_canvas()
    _log(f"Done. Wrote {len(outputs)} file(s).")
    return outputs
