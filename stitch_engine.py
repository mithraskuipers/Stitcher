"""
stitch_engine.py

Core image-stitching logic for long/scrolling screenshots.

Why this approach instead of classic panorama stitching (SIFT/RANSAC/homography)?
Scrolling screenshots are pixel-aligned - there's no rotation, scale change or
perspective shift between shots, only a vertical translation (and sometimes zero
overlap at all if the user scrolled a full page). Feature-based panorama stitchers
(cv2.Stitcher, SIFT+RANSAC) are built to solve a harder problem (arbitrary camera
motion) and are slower, heavier to install (opencv-contrib) and less reliable on
flat, repetitive UI content (toolbars, solid backgrounds) where there aren't enough
distinct keypoints.

Instead we use normalized cross-correlation template matching (cv2.matchTemplate,
TM_CCOEFF_NORMED) to find candidate vertical offsets where the top of the next
screenshot lines up with the bottom of the previous one, then confirm/rank every
candidate with a real full-width pixel-difference check and keep the *best*
(lowest error) one rather than the first one that merely clears the confidence
bar. This matters a lot for code/text screenshots, where indentation and
repeated syntax can give a wrong offset a deceptively high correlation score.
"""

from __future__ import annotations

import os
import glob
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np
from natsort import natsorted

SUPPORTED_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

ProgressCB = Optional[Callable[[str], None]]


@dataclass
class StitchConfig:
    RowSamples: int = 64
    MinOverlapPixels: int = 15
    MaxAvgError: float = 6.0
    MaxOverlapSearchPixels: int = 0          # 0 = search the whole image height
    MaxOutputHeightPixels: int = 18000
    SortMode: str = "Name"                   # "Name" or "Date"
    MinConfidence: float = 0.55              # normalized cross-correlation threshold
    FeatherPixels: int = 6                   # seam blend width in px
    SideMarginPercent: float = 0.03          # ignore scrollbars / edge chrome when matching
    MaxDiffPixelFraction: float = 0.12       # max share of pixels allowed to differ substantially
    MaxOverlapFraction: float = 0.96         # safety cap: an accepted overlap may never consume
                                              # more than this fraction of either image's height.
                                              # Repetitive UI content (long lists, code, chat, tables)
                                              # can otherwise trick template matching into reporting a
                                              # near-total or full-image "overlap", silently discarding
                                              # an entire screenshot's worth of unique content. This
                                              # guarantees every merged screenshot contributes at least
                                              # a sliver of new rows, or is rejected in favor of the
                                              # next-best candidate / a plain stack.
    DuplicateFrameMaxAvgError: float = 0.5   # if a whole incoming screenshot is (almost) pixel-identical
                                              # to the one before it - same size, avg diff below this -
                                              # it's treated as an accidental duplicate capture and
                                              # skipped outright, rather than merged via overlap logic.
    AmbiguityMinRatio: float = 2.0           # a genuinely different candidate offset must have at
                                              # least this many times the winning candidate's pixel
                                              # error (or +2.0 absolute, whichever is stricter) or the
                                              # match is treated as ambiguous and rejected. A true seam
                                              # is an isolated minimum; repetitive content produces
                                              # several similarly-good offsets instead.
    OverlapSharpnessRatio: float = 0.4       # a candidate seam's pixel error must be at most this
                                              # fraction of the "background" error level measured at
                                              # other, unrelated offsets of the same image pair. Guards
                                              # against uniformly repetitive content (lists, tables,
                                              # boilerplate code) where every offset looks equally
                                              # plausible and a low absolute error is not, by itself,
                                              # evidence of a genuine seam.
    LastSourceFolder: str = ""
    LastOutputFolder: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "StitchConfig":
        known = {f: d[f] for f in cls.__dataclass_fields__ if f in d}
        return cls(**known)

    def to_dict(self) -> dict:
        return {f: getattr(self, f) for f in self.__dataclass_fields__}


def list_images(folder: str, sort_mode: str = "Name") -> list[str]:
    files = [
        p for p in glob.glob(os.path.join(folder, "*"))
        if os.path.splitext(p)[1].lower() in SUPPORTED_EXTS
    ]
    if sort_mode == "Date":
        files.sort(key=lambda p: os.path.getmtime(p))
    else:
        files = natsorted(files)
    return files


def _load_bgr(path: str) -> np.ndarray:
    # imread doesn't handle unicode paths well on Windows; decode via numpy buffer.
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def _save_png(path: str, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError(f"Could not encode image: {path}")
    buf.tofile(path)


def _match_width(img: np.ndarray, target_width: int) -> np.ndarray:
    """Resize an image to a target width (keeping aspect ratio) if widths differ."""
    h, w = img.shape[:2]
    if w == target_width:
        return img
    scale = target_width / w
    new_h = max(1, round(h * scale))
    return cv2.resize(img, (target_width, new_h), interpolation=cv2.INTER_AREA)


def _pick_template(next_gray: np.ndarray, row_samples: int, min_std: float = 4.0,
                    max_rows: int = 400) -> tuple[int, int]:
    """
    Choose (start_row, end_row) for the matching template taken from the top of
    the next screenshot. If the first `row_samples` rows are almost uniform
    (a blank toolbar, empty line, solid background) they carry no information
    to match against and correlation becomes unreliable / prone to false
    positives, so we grow the template downward until it has real content or
    we hit `max_rows`.
    """
    h = next_gray.shape[0]
    end = min(row_samples, h)
    while end < min(h, max_rows):
        band = next_gray[0:end]
        if float(np.std(band)) >= min_std:
            break
        end = min(end + row_samples, h, max_rows)
    return 0, max(end, min(4, h))


def detect_overlap(prev_bgr: np.ndarray, next_bgr: np.ndarray, cfg: StitchConfig):
    """
    Find how many rows at the bottom of prev_bgr duplicate the top of next_bgr.

    Returns (overlap_px: int, confidence: float, avg_error: float)
    overlap_px == 0 means "no reliable overlap found".

    IMPORTANT: prev_bgr should be just the trailing slice of the accumulated
    sheet that corresponds to the *previous single screenshot's actual
    contribution to the canvas* - not the whole growing canvas, and not the
    previous screenshot's raw (pre-trim) height either. Text-heavy screenshots
    (code, chat, tables) have plenty of visually similar rows (indentation,
    blank lines, repeated UI chrome), so handing this function a search window
    that reaches into unrelated, older content lets the correlation lock onto
    a plausible-looking but wrong location. The caller is responsible for
    getting that boundary right (see stitch_folder).

    A small matching template can also simply be too short to carry enough
    distinctive content on short screenshots (e.g. RowSamples=48 is a third
    of a 213px-tall capture) - two genuinely-overlapping short snippets can
    still miss the confidence bar even though a slightly larger template of
    the same real seam would match clearly. So this tries progressively
    larger templates (RowSamples, then 2x, then 4x) before giving up,
    instead of committing to one fixed template size.
    """
    prev_h, prev_w = prev_bgr.shape[:2]
    next_h, next_w = next_bgr.shape[:2]

    prev_gray = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    next_gray = cv2.cvtColor(next_bgr, cv2.COLOR_BGR2GRAY)

    # Trim side margins to dodge scrollbars / OS chrome that can shift between shots.
    margin = int(prev_w * cfg.SideMarginPercent)
    x0, x1 = margin, max(margin + 1, prev_w - margin)

    cap = max(cfg.RowSamples, min(next_h, prev_h, 400))
    tried_sizes = sorted(set(
        s for s in (cfg.RowSamples, cfg.RowSamples * 2, cfg.RowSamples * 4)
        if s <= cap
    )) or [cap]

    best_fallback_conf = 0.0
    for attempt, size in enumerate(tried_sizes):
        overlap_px, confidence, avg_error, best_seen_conf = _detect_overlap_attempt(
            prev_gray, next_gray, x0, x1, prev_h, next_h, size, cfg
        )
        if overlap_px > 0:
            return overlap_px, confidence, avg_error
        if attempt == 0:
            best_fallback_conf = best_seen_conf

    return 0, best_fallback_conf, 999.0


def _detect_overlap_attempt(prev_gray: np.ndarray, next_gray: np.ndarray, x0: int, x1: int,
                             prev_h: int, next_h: int, row_samples_target: int, cfg: StitchConfig):
    """One matchTemplate + verification pass at a given template size. See detect_overlap."""
    t_start, t_end = _pick_template(next_gray[:, x0:x1], row_samples_target)
    row_samples = t_end - t_start
    if row_samples < 4:
        return 0, 0.0, 999.0, 0.0

    template = next_gray[t_start:t_end, x0:x1]

    search_max = cfg.MaxOverlapSearchPixels if cfg.MaxOverlapSearchPixels > 0 else prev_h
    search_max = min(search_max, prev_h)
    search_start_y = max(0, prev_h - search_max)
    search_region = prev_gray[search_start_y:prev_h, x0:x1]

    if search_region.shape[0] <= template.shape[0]:
        return 0, 0.0, 999.0, 0.0

    result = cv2.matchTemplate(search_region, template, cv2.TM_CCOEFF_NORMED).reshape(-1)

    # Gather every offset that's at least plausible, not just the single global
    # best score - repetitive content can give a false peak a slightly higher
    # correlation than the true (but visually similar) match.
    candidate_idx = np.where(result >= cfg.MinConfidence)[0]
    if candidate_idx.size == 0:
        best = float(result.max()) if result.size else 0.0
        return 0, best, 999.0, best

    # template started t_start rows into next_bgr, so the true overlap length
    # (rows of next_bgr duplicated in prev_bgr) is offset + t_start.
    candidate_overlaps = (prev_h - (search_start_y + candidate_idx)) + t_start
    candidate_conf = result[candidate_idx]

    # Sort by confidence purely to bound how many candidates we bother
    # dedup-ing/verifying; the final choice below is based on measured pixel
    # error, not on this ordering, so a locally-confident-but-wrong offset
    # can no longer win just because it was checked first.
    order = np.argsort(-candidate_conf)
    candidate_idx = candidate_idx[order]
    candidate_overlaps = candidate_overlaps[order]
    candidate_conf = candidate_conf[order]

    checked_offsets: list[int] = []
    best_seen_conf = 0.0
    # (avg_error, overlap_px, confidence, substantial_diff_fraction)
    evaluated: list[tuple[float, int, float, float]] = []

    # Safety cap: never accept an overlap that would consume almost the whole
    # of either image. Without this, highly repetitive content (long lists,
    # code, chat logs, tables) can give a spurious near-perfect correlation
    # at a near-full-height offset, which would silently swallow an entire
    # screenshot's worth of unique content into a sliver a few pixels tall.
    max_allowed_overlap = int(min(prev_h, next_h) * cfg.MaxOverlapFraction)

    for idx, overlap_px, confidence in zip(candidate_idx, candidate_overlaps, candidate_conf):
        overlap_px = int(overlap_px)
        confidence = float(confidence)
        if overlap_px < cfg.MinOverlapPixels or overlap_px > prev_h or overlap_px > next_h:
            continue
        if overlap_px > max_allowed_overlap:
            continue
        if any(abs(overlap_px - c) < max(4, row_samples // 4) for c in checked_offsets):
            continue  # essentially the same candidate as one already tried
        checked_offsets.append(overlap_px)
        best_seen_conf = max(best_seen_conf, confidence)

        # Confirm with a real pixel-difference check over the *entire* overlap
        # band and full width (minus margins) - not just the narrow matching
        # strip - to reject false positives from repetitive backgrounds.
        prev_tail = prev_gray[prev_h - overlap_px:prev_h, x0:x1].astype(np.float32)
        next_head = next_gray[0:overlap_px, x0:x1].astype(np.float32)
        abs_diff = np.abs(prev_tail - next_head)
        avg_error = float(np.mean(abs_diff))
        # A flat average is easily fooled by mostly-blank content: two
        # different lines of text on a shared white background can average
        # out to a low per-pixel error even though the actual content
        # differs, because most of the frame is matching background. Track
        # what fraction of pixels differ by a lot (a real content mismatch,
        # not compression/font-rendering jitter) as an independent check.
        diff_fraction = float(np.mean(abs_diff > 40.0))
        evaluated.append((avg_error, overlap_px, confidence, diff_fraction))

        if len(checked_offsets) >= 40:
            break  # bounded effort - region is small since it's just one screenshot tall

    if not evaluated:
        return 0, best_seen_conf, 999.0, best_seen_conf

    evaluated.sort(key=lambda t: t[0])
    best_error, best_overlap, best_confidence, best_diff_fraction = evaluated[0]

    # Ambiguity check: a genuine seam should be an isolated minimum. If some
    # other, genuinely different offset (not just a quantization neighbor of
    # the best one) scores nearly as well, there's no single defensible
    # answer - this is exactly what happens with periodic/repetitive content
    # (long lists, tables, boilerplate code), where many offsets all look
    # like plausible matches. In that situation, guessing risks silently
    # discarding real unique content, so we refuse to pick and fall back to
    # stacking the images directly (which never loses content).
    distinct_radius = max(cfg.MinOverlapPixels, row_samples)
    second_best_error = None
    for err, ov, _conf, _df in evaluated[1:]:
        if abs(ov - best_overlap) >= distinct_radius:
            second_best_error = err
            break
    if second_best_error is not None:
        if second_best_error < max(best_error * cfg.AmbiguityMinRatio, best_error + 2.0):
            return 0, best_seen_conf, 999.0, best_seen_conf

    passes_flat_cutoff = (
        best_error <= cfg.MaxAvgError and best_diff_fraction <= cfg.MaxDiffPixelFraction
    )

    # Sharp-minimum confirmation. This runs even when the candidate already
    # cleared the flat cutoff above, not only as a fallback for near-misses.
    # Repetitive UI content (long lists, tables, boilerplate code, chat logs)
    # can give *every* offset a deceptively low average error simply because
    # the whole image is visually uniform - a low absolute error alone isn't
    # proof of a real seam there. So we also require the winning candidate to
    # stand out clearly against the general error level of *other, unrelated*
    # alignments of this same image pair. If the whole pair is uniformly
    # low-error (no offset stands out), that's itself evidence there's no
    # reliable seam to find, and we fall back to stacking the images directly
    # (never losing content) rather than guessing.
    baseline = _background_error_level(prev_gray, next_gray, x0, x1, prev_h, next_h,
                                        cfg.MinOverlapPixels, exclude_overlap=best_overlap,
                                        exclude_radius=max(4, row_samples // 2))

    if baseline is None:
        # Not enough range in this pair to sample a baseline (e.g. very short
        # screenshots) - fall back to the flat cutoff alone.
        if passes_flat_cutoff:
            return best_overlap, best_confidence, best_error, best_seen_conf
        return 0, best_seen_conf, 999.0, best_seen_conf

    if baseline <= 0:
        # Degenerate case (perfectly flat image everywhere) - trust the flat cutoff.
        if passes_flat_cutoff:
            return best_overlap, best_confidence, best_error, best_seen_conf
        return 0, best_seen_conf, 999.0, best_seen_conf

    sharpness_ratio = best_error / baseline

    if passes_flat_cutoff and sharpness_ratio <= cfg.OverlapSharpnessRatio:
        return best_overlap, best_confidence, best_error, best_seen_conf

    # The best candidate missed the strict cutoff outright. Real captures
    # routinely add a few levels of per-pixel noise to genuinely-identical
    # content (subpixel font rendering / anti-aliasing jitter, PNG
    # re-encoding, etc.), so a flat error ceiling alone is too brittle -
    # allow a relaxed absolute error as long as it's still a clearly sharp
    # minimum against the baseline.
    if best_diff_fraction <= cfg.MaxDiffPixelFraction:
        relaxed_cap = min(cfg.MaxAvgError * 2.5, baseline * cfg.OverlapSharpnessRatio)
        if best_error <= max(cfg.MaxAvgError, relaxed_cap) and sharpness_ratio <= cfg.OverlapSharpnessRatio:
            return best_overlap, best_confidence, best_error, best_seen_conf

    return 0, best_seen_conf, 999.0, best_seen_conf


def _background_error_level(prev_gray: np.ndarray, next_gray: np.ndarray, x0: int, x1: int,
                             prev_h: int, next_h: int, min_overlap: int,
                             exclude_overlap: int, exclude_radius: int,
                             n_samples: int = 6) -> Optional[float]:
    """
    Estimate the typical pixel-difference error for *unrelated* alignments of
    this same image pair, by sampling a handful of overlap sizes spread
    across the valid range (skipping ones too close to the candidate being
    judged). Used only to tell whether a borderline candidate's error is a
    genuine, sharp minimum rather than just generic image-to-image noise.
    """
    max_overlap = min(prev_h, next_h)
    if max_overlap <= min_overlap:
        return None

    offsets = np.linspace(min_overlap, max_overlap - 1, num=n_samples * 2).astype(int)
    errors = []
    for ov in offsets:
        ov = int(ov)
        if abs(ov - exclude_overlap) < exclude_radius:
            continue
        prev_tail = prev_gray[prev_h - ov:prev_h, x0:x1].astype(np.float32)
        next_head = next_gray[0:ov, x0:x1].astype(np.float32)
        errors.append(float(np.mean(np.abs(prev_tail - next_head))))
        if len(errors) >= n_samples:
            break

    if not errors:
        return None
    return float(np.median(errors))


def _feather_blend(prev_bgr: np.ndarray, next_bgr: np.ndarray, overlap_px: int, feather: int) -> np.ndarray:
    """
    Crop the duplicated rows from next_bgr and, for a few pixels right at the seam,
    linearly cross-fade prev's tail into next's head to hide any 1-2px misalignment
    or compression noise. Returns the piece to append below prev_bgr (i.e. NOT prev
    itself - caller vstacks this onto prev with the overlap already removed).
    """
    feather = max(0, min(feather, overlap_px, next_bgr.shape[0] - 1))
    cropped_next = next_bgr[overlap_px:]

    if feather == 0:
        return cropped_next

    prev_h = prev_bgr.shape[0]
    prev_feather_zone = prev_bgr[prev_h - feather:prev_h].astype(np.float32)
    next_feather_zone = next_bgr[overlap_px - feather:overlap_px].astype(np.float32)

    alphas = np.linspace(0.0, 1.0, feather).reshape(-1, 1, 1)
    blended = (prev_feather_zone * (1 - alphas) + next_feather_zone * alphas).astype(np.uint8)

    # Overwrite the tail of prev in-place is not possible (prev already committed to
    # canvas by caller), so instead we prepend the blended strip in place of the
    # last `feather` rows of prev by returning it as part of the new piece and
    # letting the caller trim prev's canvas by `feather` rows before vstacking.
    return np.vstack([blended, cropped_next])


def stitch_folder(
    source_folder: str,
    output_folder: str,
    cfg: StitchConfig,
    log: ProgressCB = None,
    stop_flag: Optional[Callable[[], bool]] = None,
) -> list[str]:
    """
    Stitch every screenshot in source_folder into one or more long images in
    output_folder, splitting whenever MaxOutputHeightPixels would be exceeded.
    Returns the list of output file paths written.
    """
    def _log(msg: str):
        if log:
            log(msg)

    os.makedirs(output_folder, exist_ok=True)
    files = list_images(source_folder, cfg.SortMode)
    if not files:
        _log("No supported images found in source folder.")
        return []

    _log(f"Found {len(files)} images. Sort mode: {cfg.SortMode}")

    outputs: list[str] = []
    canvas: Optional[np.ndarray] = None

    # How far back into the canvas the next overlap search is allowed to
    # look. This is bounded by the *raw* height of the most recently
    # processed screenshot, not by how many rows of it survived deduping
    # (rows that got trimmed as duplicates of an even-earlier screenshot are
    # pixel-equivalent to that earlier screenshot's copy, so the content is
    # still legitimately present in the canvas - just physically shorter).
    # Capping this too tightly breaks large-overlap sequences (e.g. slow
    # scrolling where consecutive shots share >50% of their rows); capping
    # it too loosely (unbounded, or by the whole growing canvas) lets
    # repetitive text/UI content match somewhere far away and wrong. The
    # raw height of the immediately preceding screenshot is the correct,
    # tight bound: an overlap between two adjacent screenshots can never be
    # taller than either one of them.
    last_raw_height = 0
    last_raw_img: Optional[np.ndarray] = None
    part_index = 1


    def flush_canvas():
        nonlocal canvas, part_index
        if canvas is None:
            return
        out_path = os.path.join(output_folder, f"Stitched_{part_index:03d}.png")
        _save_png(out_path, canvas)
        outputs.append(out_path)
        _log(f"Saved {out_path}  ({canvas.shape[1]}x{canvas.shape[0]}px)")
        part_index += 1
        canvas = None

    for i, path in enumerate(files):
        if stop_flag and stop_flag():
            _log("Stopped by user.")
            break

        name = os.path.basename(path)
        img = _load_bgr(path)

        if canvas is None:
            canvas = img
            last_raw_height = img.shape[0]
            last_raw_img = img
            _log(f"[{i+1}/{len(files)}] {name} -> start of new sheet")
            continue

        if img.shape[1] != canvas.shape[1]:
            img = _match_width(img, canvas.shape[1])

        # Accidental duplicate capture (same screenshot taken twice, or no
        # scrolling happened between shots): if this image is essentially
        # pixel-identical to the previous one, skip it outright rather than
        # letting overlap-detection merge it (which would either produce a
        # near-zero-content sliver or, worse, duplicate a whole page).
        if last_raw_img is not None and img.shape == last_raw_img.shape:
            dup_error = float(np.mean(np.abs(
                img.astype(np.int16) - last_raw_img.astype(np.int16)
            )))
            if dup_error <= cfg.DuplicateFrameMaxAvgError:
                _log(f"[{i+1}/{len(files)}] {name} -> duplicate of previous screenshot, skipped")
                continue

        # Only search back as far as the previous screenshot's own raw
        # height - an overlap can never be taller than either screenshot
        # involved, and searching further risks matching similar-looking
        # but wrong content elsewhere in a long, text-heavy document.
        search_bound = last_raw_height
        if cfg.MaxOverlapSearchPixels > 0:
            search_bound = min(search_bound, cfg.MaxOverlapSearchPixels)
        search_bound = min(search_bound, canvas.shape[0])
        prev_search_slice = canvas[canvas.shape[0] - search_bound:]

        overlap_px, confidence, avg_error = detect_overlap(prev_search_slice, img, cfg)

        if overlap_px > 0:
            piece = _feather_blend(prev_search_slice, img, overlap_px, cfg.FeatherPixels)
            trim = min(cfg.FeatherPixels, overlap_px, canvas.shape[0])
            base = canvas[: canvas.shape[0] - trim] if trim > 0 else canvas
            new_height = base.shape[0] + piece.shape[0]
            _log(
                f"[{i+1}/{len(files)}] {name} -> overlap {overlap_px}px "
                f"(confidence {confidence:.2f}, avg diff {avg_error:.1f})"
            )
        else:
            piece = img
            base = canvas
            new_height = base.shape[0] + piece.shape[0]
            _log(f"[{i+1}/{len(files)}] {name} -> no overlap detected, stacked directly")

        if new_height > cfg.MaxOutputHeightPixels and canvas.shape[0] > 0:
            # Finalize what we have, start a fresh sheet with this image (unmodified,
            # since it wasn't actually merged into the flushed sheet).
            flush_canvas()
            canvas = img
            last_raw_height = img.shape[0]
            last_raw_img = img
            continue

        canvas = np.vstack([base, piece])
        # Bound the *next* search by this screenshot's own raw height, not
        # by how many rows of it survived deduping - rows trimmed here were
        # duplicates of earlier content, and that earlier content is still
        # sitting in the canvas just above the seam, so it's still a valid
        # match target for the next screenshot's overlap.
        last_raw_height = img.shape[0]
        last_raw_img = img

    flush_canvas()
    _log(f"Done. Wrote {len(outputs)} file(s).")
    return outputs
