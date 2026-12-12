"""Measure the projected rotation of marked arm links in saved camera frames.

Offline only: the inputs are decoded frames. Every frame is measured directly
against one reference frame. No state is carried from one frame to the next, so
a rejected frame yields no angle and nothing is interpolated or extrapolated.

For each link the reference frame supplies a hand-marked polygon on the link's
surface and one or more identity boxes (a printed tag, a coloured band).
Square blocks inside the polygon are located in the new frame by zero-mean
normalised correlation, which is unchanged by a gain or offset in brightness
such as a hand's shadow. A two-dimensional rotation, translation and single
scale is fitted to the block positions. The link's angle is accepted only if
enough blocks agree across enough of the link's length and at least one
identity box, resampled through the fitted motion, still shows the reference
pattern. An occluded or misidentified link therefore returns no angle.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class TrackerSettings:
    block_px: int = 27  # side of each correlation block
    max_blocks: int = 90
    block_spacing_px: int = 6
    # A block is used only if it stops resembling itself when slid this far in any
    # direction, so its position is fixed along both image axes.
    self_shift_px: int = 3
    max_self_similarity: float = 0.93
    # The same test on every match: the correlation must fall by this much when the
    # block is slid `self_shift_px` from its best position, or the match is discarded.
    # Smooth plastic correlates almost as well anywhere nearby and fails this.
    min_peak_drop: float = 0.03
    smooth_sigma_px: float = 1.0
    min_block_contrast: float = 2.0  # grey-level standard deviation in a block
    search_px: int = 48  # first-pass search radius about the reference position
    coarse_score: float = 0.60
    coarse_fit_px: float = 3.0
    coarse_min_blocks: int = 5
    refine_px: int = 5  # second-pass radius after undoing the first fit
    refine_score: float = 0.80
    fit_px: float = 1.5  # largest residual of a block that counts as agreeing
    min_blocks: int = 8
    min_span_px: float = 65.0  # extent of agreeing blocks along the link
    # Agreeing blocks must also reach across this share of the reference blocks' extent,
    # so a short visible stub of a half-hidden link is not measured.
    min_span_fraction: float = 0.6
    # At least this share of the reference blocks must agree, so a link that is half
    # hidden is not measured from the remainder.
    min_visible_fraction: float = 0.4
    # Each end third of the link must hold this many reference blocks and this many
    # agreeing blocks, so the angle always rests on both ends of the link.
    min_end_blocks: int = 4
    scale_range: tuple[float, float] = (0.92, 1.08)
    identity_score: float = 0.75
    identity_search_px: int = 4  # slack for the fit's error at the identity box
    max_angle_sigma_deg: float = 0.20


@dataclass(frozen=True)
class LinkReference:
    name: str
    polygon: tuple[tuple[float, float], ...]
    identity_boxes: tuple[tuple[str, tuple[int, int, int, int]], ...]
    centres: np.ndarray  # (n, 2) float32 block centres in the reference frame
    axis: tuple[float, float]  # unit vector along the link in the reference frame
    extent_px: float  # extent of the block centres along `axis`
    image: np.ndarray  # smoothed float32 reference frame


def prepare(gray: np.ndarray, settings: TrackerSettings) -> np.ndarray:
    """Return the smoothed float32 image that every correlation uses."""
    if gray.ndim != 2:
        raise ValueError("Expected a single-channel image")
    image = gray.astype(np.float32)
    if settings.smooth_sigma_px > 0:
        image = cv2.GaussianBlur(image, (0, 0), settings.smooth_sigma_px)
    return image


def build_reference(
    name: str,
    gray: np.ndarray,
    polygon,
    identity_boxes,
    settings: TrackerSettings = TrackerSettings(),
) -> LinkReference:
    """Choose correlation blocks that lie wholly inside the marked polygon."""
    image = prepare(gray, settings)
    half = settings.block_px // 2
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(mask, [np.asarray(polygon, np.int32)], 255)
    kernel = np.ones((settings.block_px, settings.block_px), np.uint8)
    mask = cv2.erode(mask, kernel, borderValue=0)
    mask[:half] = mask[-half:] = 0
    mask[:, :half] = mask[:, -half:] = 0
    centres = _select_blocks(image, mask, settings)
    axis, extent = (1.0, 0.0), 0.0
    if len(centres) >= 2:
        _, _, rows = np.linalg.svd(centres - centres.mean(0), full_matrices=False)
        axis = (float(rows[0, 0]), float(rows[0, 1]))
        extent = float(np.ptp(centres @ rows[0]))
    boxes = tuple((str(label), tuple(int(v) for v in box)) for label, box in identity_boxes)
    if not boxes:
        raise ValueError("Each link needs at least one identity box")
    for _, (x, y, w, h) in boxes:
        if x < 0 or y < 0 or w < 5 or h < 5 or x + w > gray.shape[1] or y + h > gray.shape[0]:
            raise ValueError("Identity box lies outside the reference frame")
    return LinkReference(
        name=name,
        polygon=tuple((float(x), float(y)) for x, y in polygon),
        identity_boxes=boxes,
        centres=centres,
        axis=axis,
        extent_px=extent,
        image=image,
    )


def _ring(shift):
    """Eight offsets at distance `shift`: along both axes and both diagonals."""
    diagonal = max(1, round(shift / math.sqrt(2)))
    offsets = [(shift, 0), (-shift, 0), (0, shift), (0, -shift)]
    return offsets + [(a * diagonal, b * diagonal) for a in (-1, 1) for b in (-1, 1)]


def _select_blocks(image, mask, settings):
    """Most sharply localised blocks first, at least `block_spacing_px` apart."""
    half, shift = settings.block_px // 2, settings.self_shift_px
    offsets = _ring(shift)
    scored = []
    for y, x in zip(*np.nonzero(mask)):
        if x % 3 or y % 3:
            continue
        window = image[y - half - shift : y + half + shift + 1, x - half - shift : x + half + shift + 1]
        if window.shape != (settings.block_px + 2 * shift,) * 2:
            continue
        block = window[shift:-shift, shift:-shift]
        if block.std() < settings.min_block_contrast:
            continue
        score = cv2.matchTemplate(window, block, cv2.TM_CCOEFF_NORMED)
        worst = max(float(score[shift + dy, shift + dx]) for dx, dy in offsets)
        if worst <= settings.max_self_similarity:
            scored.append((worst, int(x), int(y)))
    kept: list[tuple[int, int]] = []
    for _, x, y in sorted(scored):
        if all((x - a) ** 2 + (y - b) ** 2 >= settings.block_spacing_px**2 for a, b in kept):
            kept.append((x, y))
            if len(kept) == settings.max_blocks:
                break
    return np.asarray(kept, np.float32).reshape(-1, 2)


def _peak(score: np.ndarray) -> tuple[float, float, float]:
    """Best correlation and its position, refined by a parabola in x and in y."""
    _, best, _, (px, py) = cv2.minMaxLoc(score)
    dx = dy = 0.0
    if 0 < px < score.shape[1] - 1:
        a, b, c = score[py, px - 1], score[py, px], score[py, px + 1]
        if (d := a - 2 * b + c) < 0:
            dx = float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))
    if 0 < py < score.shape[0] - 1:
        a, b, c = score[py - 1, px], score[py, px], score[py + 1, px]
        if (d := a - 2 * b + c) < 0:
            dy = float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))
    return float(best), px + dx, py + dy


def _locate(reference, image, centres, radius, block_px, floor, shift=0, drop=0.0):
    """Find each reference block in `image` within `radius` of its own position.

    With `shift` set, the search is widened by `shift` and a match is kept only if
    the correlation at every offset `shift` away is at least `drop` below the best.
    """
    half = block_px // 2
    offsets = _ring(shift) if shift else []
    radius += shift
    height, width = image.shape
    rows, places = [], []
    for index, (cx, cy) in enumerate(np.rint(centres).astype(int)):
        x0, x1 = max(cx - half - radius, 0), min(cx + half + radius + 1, width)
        y0, y1 = max(cy - half - radius, 0), min(cy + half + radius + 1, height)
        if x1 - x0 <= block_px or y1 - y0 <= block_px:
            continue
        block = reference[cy - half : cy + half + 1, cx - half : cx + half + 1]
        window = image[y0:y1, x0:x1]
        if window.std() < 1e-3:
            continue
        score = cv2.matchTemplate(window, block, cv2.TM_CCOEFF_NORMED)
        best, px, py = _peak(score)
        if not math.isfinite(best) or best < floor:
            continue
        if shift:
            ix, iy = round(px), round(py)
            if not (shift <= ix < score.shape[1] - shift and shift <= iy < score.shape[0] - shift):
                continue  # best position is at the edge of the search
            if best - max(float(score[iy + dy, ix + dx]) for dx, dy in offsets) < drop:
                continue
        rows.append(index)
        places.append((x0 + px + half, y0 + py + half))
    return np.asarray(rows, int), np.asarray(places, np.float32).reshape(-1, 2)


def _similarity(source, target, tolerance):
    """Rotation, translation and one scale; membership is rechecked after refit."""
    if len(source) < 3:
        return None, None
    matrix, _ = cv2.estimateAffinePartial2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=tolerance, confidence=0.995
    )
    if matrix is None:
        return None, None
    residual = np.linalg.norm(source @ matrix[:, :2].T + matrix[:, 2] - target, axis=1)
    return matrix, residual <= tolerance


def _identity(link, image, matrix, settings):
    """Correlate each identity box, resampled through the fit, with the reference."""
    back = cv2.warpAffine(
        image,
        matrix,
        (link.image.shape[1], link.image.shape[0]),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=float("nan"),
    )
    scores = {}
    slack = settings.identity_search_px
    height, width = back.shape
    for label, (x, y, w, h) in link.identity_boxes:
        a = link.image[y : y + h, x : x + w]
        b = back[max(y - slack, 0) : min(y + h + slack, height), max(x - slack, 0) : min(x + w + slack, width)]
        if not np.isfinite(b).all() or b.std() < 1e-3 or a.std() < 1e-3:
            scores[label] = None  # the box has left the frame or is blank
            continue
        scores[label] = float(cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED).max())
    return scores, back


def measure_link(
    link: LinkReference, gray: np.ndarray, settings: TrackerSettings = TrackerSettings()
) -> dict:
    """Measure one link in one frame. `accepted` is False unless every gate passes."""
    result: dict = {"accepted": False, "n_ref": int(len(link.centres))}
    along = link.centres @ np.asarray(link.axis, np.float32)
    thirds = along.min() + link.extent_px * np.array([1 / 3, 2 / 3]) if len(along) else np.zeros(2)
    if gray.shape != link.image.shape:
        raise ValueError("Frame and reference sizes differ")
    if len(link.centres) < settings.min_blocks:
        return {**result, "reason": "too few reference blocks"}
    if min((along < thirds[0]).sum(), (along > thirds[1]).sum()) < settings.min_end_blocks:
        return {**result, "reason": "reference has too few blocks at one end of the link"}
    image = prepare(gray, settings)
    rows, places = _locate(
        link.image, image, link.centres, settings.search_px, settings.block_px, settings.coarse_score
    )
    result["n_coarse"] = int(len(rows))
    if len(rows) < settings.coarse_min_blocks:
        return {**result, "reason": "link not found"}
    coarse, agree = _similarity(link.centres[rows], places, settings.coarse_fit_px)
    if coarse is None or agree.sum() < settings.coarse_min_blocks:
        return {**result, "reason": "no consistent coarse motion"}
    # Undo the coarse motion so blocks are compared upright, then measure the remainder.
    back = cv2.warpAffine(
        image,
        coarse,
        (image.shape[1], image.shape[0]),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    rows, residual_places = _locate(
        link.image, back, link.centres, settings.refine_px, settings.block_px, settings.refine_score,
        settings.self_shift_px, settings.min_peak_drop,
    )
    result["n_matched"] = int(len(rows))
    if len(rows) < settings.min_blocks:
        return {**result, "reason": "too few visible blocks"}
    source = link.centres[rows]
    target = residual_places @ coarse[:, :2].T + coarse[:, 2]
    matrix, agree = _similarity(source, target, settings.fit_px)
    if matrix is None:
        return {**result, "reason": "no consistent motion"}
    inside, there = source[agree], target[agree]
    result["n_inliers"] = int(agree.sum())
    if agree.sum() < settings.min_blocks:
        return {**result, "reason": "too few agreeing blocks"}
    scale = float(np.linalg.norm(matrix[:, 0]))
    reach = inside @ np.asarray(link.axis, np.float32)
    span = float(np.ptp(reach))
    ends = [int((reach < thirds[0]).sum()), int((reach > thirds[1]).sum())]
    error = np.linalg.norm(inside @ matrix[:, :2].T + matrix[:, 2] - there, axis=1)
    rms = float(np.sqrt(np.mean(error**2)))
    lever = float(np.sqrt(np.sum((inside - inside.mean(0)) ** 2)))
    # One-sigma angle uncertainty of a least-squares rotation with residual `rms`.
    sigma = math.degrees(rms / lever) if lever > 0 else math.inf
    scores, _ = _identity(link, image, matrix, settings)
    verified = sorted(k for k, v in scores.items() if v is not None and v >= settings.identity_score)
    result.update(
        span_px=span,
        span_fraction=span / link.extent_px if link.extent_px else 0.0,
        end_blocks=ends,
        scale=scale,
        rms_px=rms,
        max_px=float(error.max()),
        visible_fraction=float(agree.sum() / len(link.centres)),
        angle_sigma_deg=sigma,
        identity_scores=scores,
        identity_verified=verified,
        candidate_angle_deg=math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])),
    )
    low, high = settings.scale_range
    if span < settings.min_span_px or span < settings.min_span_fraction * link.extent_px:
        return {**result, "reason": "agreeing blocks cover too little of the link"}
    if min(ends) < settings.min_end_blocks:
        return {**result, "reason": "too few agreeing blocks at one end of the link"}
    if result["visible_fraction"] < settings.min_visible_fraction:
        return {**result, "reason": "less than the required share of the link is visible"}
    if not low <= scale <= high:
        return {**result, "reason": "scale outside range"}
    if sigma > settings.max_angle_sigma_deg:
        return {**result, "reason": "angle uncertainty too large"}
    if not verified:
        return {**result, "reason": "link identity not verified"}
    result.update(accepted=True, angle_deg=result["candidate_angle_deg"])
    return result


def measure_relative(
    upper: LinkReference,
    forearm: LinkReference,
    gray: np.ndarray,
    settings: TrackerSettings = TrackerSettings(),
) -> dict:
    """Forearm rotation minus upper-arm rotation, or None when either link is rejected."""
    u = measure_link(upper, gray, settings)
    f = measure_link(forearm, gray, settings)
    angle = sigma = None
    if u["accepted"] and f["accepted"]:
        angle = f["angle_deg"] - u["angle_deg"]
        sigma = math.hypot(f["angle_sigma_deg"], u["angle_sigma_deg"])
    return {
        "upper": u,
        "forearm": f,
        "relative_image_angle_deg": angle,
        "relative_angle_sigma_deg": sigma,
    }


def settings_record(settings: TrackerSettings = TrackerSettings()) -> dict:
    return asdict(settings)
