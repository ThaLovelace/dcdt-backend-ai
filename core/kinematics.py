"""
kinematics.py
-------------
Kinematic feature extraction (K1–K5) for the dCDT analysis pipeline.

Each public function computes one biomarker family and returns None when
the data are insufficient or the hardware does not provide the required
sensor signal.  The orchestrator ``extract_all_features`` calls them in
order and assembles the final feature dict consumed by ``inference.py``.

Dual-Trajectory Architecture (this revision)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The fundamental conflict between K1 (tremor) and K2 (velocity) is resolved
by computing **two separate reference trajectories** for each stroke inside
the orchestrator, rather than reusing the single balanced SG output from
preprocessing:

  Trajectory A  — "Balanced" SG filter (window ≈ 50 ms of signal).
      Produced by ``preprocessing.process_strokes`` and stored in
      ``smoothed_x`` / ``smoothed_y``.  Used exclusively by **K2** to
      measure intended movement velocity with tremor de-inflated.

  Trajectory B  — "Stiff" SG filter (minimum 21 samples, poly order 2).
      Computed on-demand inside ``compute_k1_rms`` via
      ``_build_stiff_reference``.  Represents the slowly-varying "ideal
      path" the patient meant to draw.  The stiff filter spans enough
      samples to average over 2–3 full tremor cycles (typical pathological
      tremor is 4–8 Hz) so it cannot track tremor oscillations.  The
      residual  raw − stiff  therefore captures ALL high-frequency noise,
      including the pathological tremor that the balanced filter was
      previously absorbing.

Why this fixes the conflict
~~~~~~~~~~~~~~~~~~~~~~~~~~~
A balanced SG filter (window ~ 50 ms) partially tracks moderate jitter,
folding small-amplitude tremor into its smoothed output and making the
RMS residual too small to reliably trigger K1.  The stiff reference is
deliberately inflexible; any high-frequency oscillation always registers
as residual error.  K2 is wholly unaffected because it consumes the
pre-existing balanced Trajectory A from preprocessing.

K5 Segmentation improvements (this revision)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
* Per-stroke classifier scores are emitted as a structured audit log
  (``k5_segmentation_log`` in the returned feature dict) so clinical
  review can inspect every classification decision.
* HIGH-PRIORITY OVERRIDE RULE: any stroke with straightness index
  > _K5_STRAIGHT_PRIORITY_THRESHOLD (>0.9) AND whose first point falls
  within _K5_CENTRE_PROXIMITY_RATIO (0.35) × clock_radius of the centre
  is force-promoted to "hand" (score clamped to 1.0), regardless of its
  arc-length rank.  This catches the short-but-perfectly-straight hour
  hand drawn first — a common clinical scenario.

References
----------
Souillard-Mandar et al. (2016) — §3.2 velocity, §3.3 segmentation.
Davis et al. (2014) — CDT digital biomarker definitions.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.signal import savgol_filter

if TYPE_CHECKING:
    from models.schemas import StrokePoint

# ---------------------------------------------------------------------------
# Constants — general
# ---------------------------------------------------------------------------

K4_NOISE_FILTER_MS: float       = 500.0
DRAWING_ORDER_ANOMALY_FLAG      = "DRAWING_ORDER_ANOMALY"
PRESSURE_NOT_SUPPORTED_FLAG     = "PRESSURE_NOT_SUPPORTED"
K5_SEGMENTATION_FAILED_FLAG     = "K5_SEGMENTATION_FAILED"
K5_FALLBACK_USED_FLAG           = "K5_FALLBACK_LONGEST_STROKES"

# ---------------------------------------------------------------------------
# Constants — K1 stiff reference (Trajectory B)
# ---------------------------------------------------------------------------

# Low polynomial order makes the fitted curve inflexible (quadratic only).
# Order 3 (cubic) would follow moderate curves; order 2 will not.
K1_STIFF_POLY_ORDER: int = 2

# Target duration (ms) the stiff window must span.  350 ms reliably covers
# > 2 full cycles of the slowest clinically relevant tremor (4 Hz → 250 ms/cycle).
# This value drives the *dynamic* window calculation in compute_k1_rms so the
# filter adapts to any device sampling rate (60 Hz, 120 Hz, 240 Hz, …).
TARGET_STIFF_WINDOW_MS: float = 350.0

# Minimum window in samples — absolute floor regardless of sampling rate.
# Ensures at least a meaningful polynomial fit even for very-high-Hz devices.
K1_STIFF_MIN_WINDOW: int = 21

# Hard upper cap (must stay odd).  Prevents runaway windows on long strokes.
K1_STIFF_MAX_WINDOW: int = 101

# ---------------------------------------------------------------------------
# Constants — K5 hand classifier
# ---------------------------------------------------------------------------

_W_LENGTH:   float = 0.40   # F1: normalised arc-length
_W_STRAIGHT: float = 0.35   # F2: straightness index
_W_RADIAL:   float = 0.25   # F3: radial origin proximity

_HAND_SCORE_THRESHOLD: float = 0.50

# High-priority override thresholds (see module docstring)
_K5_STRAIGHT_PRIORITY_THRESHOLD: float = 0.90   # straightness > 90 %
_K5_CENTRE_PROXIMITY_RATIO:      float = 0.35   # first point within 35 % of radius


# ===========================================================================
# K1 — Tremor (RMS deviation against stiff reference — Trajectory B)
# ===========================================================================

def _build_stiff_reference(
    raw_x:         list[float],
    raw_y:         list[float],
    n_points:      int,
    dynamic_window: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Trajectory B: a stiff (wide-window, low-order) SG reference.

    This reference is intentionally inflexible.  It cannot track
    high-frequency tremor oscillations, so the deviation between raw
    data and this reference captures ALL pathological tremor that a
    balanced filter would absorb.

    Window selection
    ----------------
    When ``dynamic_window`` is supplied (computed from actual timestamps
    in ``compute_k1_rms``), it is used as the starting window size.
    Otherwise the function falls back to K1_STIFF_MIN_WINDOW (21).
    In both cases the window is clamped to
    min(K1_STIFF_MAX_WINDOW, n_points) and forced odd.  For short strokes
    (< 21 points, rare for kinematic-eligible data), the window degrades
    gracefully to the stroke length.

    Parameters
    ----------
    raw_x, raw_y : list[float]
        Raw pixel coordinates of a single stroke.
    n_points : int
        Number of sample points in the stroke.
    dynamic_window : int | None
        Pre-computed window size from ``compute_k1_rms`` (already odd,
        already floored to K1_STIFF_MIN_WINDOW).  Pass None to fall back
        to the hardcoded minimum.

    Returns
    -------
    (ref_x, ref_y) : tuple[np.ndarray, np.ndarray]
        Stiff reference coordinates, same length as input arrays.
    """
    x_arr = np.asarray(raw_x, dtype=float)
    y_arr = np.asarray(raw_y, dtype=float)

    base_window = dynamic_window if dynamic_window is not None else K1_STIFF_MIN_WINDOW

    # Clamp window to what data allows and the hard upper cap, keep odd
    window = min(base_window, K1_STIFF_MAX_WINDOW, n_points)
    if window % 2 == 0:
        window = max(window - 1, 3)

    # Polynomial order must be strictly less than window
    poly = min(K1_STIFF_POLY_ORDER, window - 1)

    ref_x = savgol_filter(x_arr, window, poly, deriv=0, mode="interp")
    ref_y = savgol_filter(y_arr, window, poly, deriv=0, mode="interp")
    return ref_x, ref_y


def compute_k1_rms(
    raw_x:      list[float],
    raw_y:      list[float],
    device_dpi: float,
    t_arr:      list[float] | None = None,
) -> float | None:
    """
    Compute K1: RMS deviation of raw coordinates from the stiff reference
    (Trajectory B).

    Dual-trajectory rationale
    -------------------------
    The previous implementation compared raw data against the balanced
    Trajectory A output.  Because the balanced filter adapts to moderate
    jitter, it partially tracked tremor, making the RMS residual too
    small.  By using the stiff reference, any oscillation that the
    balanced filter would absorb — including pathological tremor — is
    fully preserved in the residual and captured by K1.

    The ``smoothed_x / smoothed_y`` parameters of the old signature
    have been removed.  K1 now builds its own Trajectory B internally,
    ensuring complete decoupling from K2's smoothing path.

    Dynamic stiff-window selection
    --------------------------------
    The stiff SG window must span at least TARGET_STIFF_WINDOW_MS (350 ms)
    of signal so it reliably averages over ≥ 2 full pathological tremor
    cycles (4–8 Hz → 125–250 ms/cycle).  At 60 Hz, 21 samples ≈ 350 ms;
    at 120 Hz the same 21 samples span only 175 ms — insufficient.

    When ``t_arr`` is provided, the median inter-sample interval is used
    to compute the window dynamically::

        dt_median      = median(diff(t_arr))          # ms per sample
        dynamic_window = round(350 / dt_median)       # samples needed
        → enforce odd, floor to K1_STIFF_MIN_WINDOW

    When ``t_arr`` is None (legacy / testing path), the function falls
    back to K1_STIFF_MIN_WINDOW (21), which is correct at 60 Hz.

    Formula (spec §3.5.4.1, updated)::

        ref_x, ref_y = stiff_SG(raw_x, raw_y)   # Trajectory B
        RMS_px       = sqrt( mean( (raw−ref_x)² + (raw−ref_y)² ) )
        RMS_cm       = RMS_px / (device_dpi / 2.54)

    Parameters
    ----------
    raw_x, raw_y : list[float]
        Original (unsmoothed) pixel coordinates from the canvas.
    device_dpi : float
        Device screen DPI for pixel→cm conversion.
    t_arr : list[float] | None
        Timestamps in milliseconds for each sample point in the stroke.
        When provided, the stiff-reference window is computed dynamically
        so the filter correctly spans TARGET_STIFF_WINDOW_MS regardless of
        the device sampling rate.  Pass None to fall back to the hardcoded
        K1_STIFF_MIN_WINDOW = 21 (correct for ~60 Hz devices).

    Returns
    -------
    float
        RMS tremor deviation in centimetres.
    None
        Returned for empty strokes or invalid / zero DPI.
    """
    if device_dpi <= 0 or len(raw_x) == 0:
        return None

    # ------------------------------------------------------------------
    # Compute dynamic stiff window from actual timestamps (Fix #3)
    # ------------------------------------------------------------------
    dynamic_window: int | None = None
    if t_arr is not None and len(t_arr) >= 2:
        dt_median = float(np.median(np.diff(t_arr)))
        if dt_median > 0:
            raw_window = int(round(TARGET_STIFF_WINDOW_MS / dt_median))
            # Enforce odd
            if raw_window % 2 == 0:
                raw_window += 1
            # Apply minimum floor
            dynamic_window = max(raw_window, K1_STIFF_MIN_WINDOW)
            # Ensure floor is also odd
            if dynamic_window % 2 == 0:
                dynamic_window += 1

    ref_x, ref_y = _build_stiff_reference(raw_x, raw_y, len(raw_x), dynamic_window)

    raw_x_arr = np.asarray(raw_x, dtype=float)
    raw_y_arr = np.asarray(raw_y, dtype=float)
    sq_dev    = (raw_x_arr - ref_x) ** 2 + (raw_y_arr - ref_y) ** 2
    rms_px    = float(np.sqrt(np.mean(sq_dev)))
    return rms_px / (device_dpi / 2.54)


# ===========================================================================
# K2 — Bradykinesia (average velocity using Trajectory A)
# ===========================================================================

def _smoothed_arc_length_px(
    smoothed_x: list[float],
    smoothed_y: list[float],
) -> float:
    """
    Euclidean arc-length of a balanced-smoothed stroke (Trajectory A).

    Using smoothed rather than raw coordinates prevents tremor artefacts
    from inflating the measured path length and deflating velocity
    (Souillard-Mandar et al., 2016, §3.2).
    """
    if len(smoothed_x) < 2:
        return 0.0
    sx = np.asarray(smoothed_x, dtype=float)
    sy = np.asarray(smoothed_y, dtype=float)
    return float(np.sum(np.sqrt(np.diff(sx) ** 2 + np.diff(sy) ** 2)))


def compute_k2_velocity(
    processed_strokes: list[dict],
    device_dpi:        float,
) -> float | None:
    """
    Compute K2: mean drawing velocity using the balanced SG trajectory (A).

    Wholly independent of the K1 stiff reference.  The balanced Trajectory A
    from preprocessing correctly represents intended movement without
    tremor-induced path inflation.

    Formula::

        arc_cm_i = smoothed_arc_px(i) / px_per_cm
        dur_s_i  = duration_ms_i / 1000
        K2       = Σ arc_cm_i / Σ dur_s_i   (distance-weighted mean)

    Parameters
    ----------
    processed_strokes : list[dict]
        Stroke summaries from preprocessing.process_strokes.
        Only strokes with eligible_for_kinematics == True contribute.
    device_dpi : float
        Device DPI.  Falls back to 96 DPI when ≤ 0.

    Returns
    -------
    float
        Session average velocity in cm/s, or None when no eligible data.
    """
    px_per_cm = (device_dpi / 2.54) if device_dpi > 0 else (96.0 / 2.54)

    total_len_cm: float = 0.0
    total_time_s: float = 0.0

    for stroke in processed_strokes:
        if not stroke.get("eligible_for_kinematics"):
            continue
        duration_s = stroke["duration_ms"] / 1000.0
        if duration_s <= 0:
            continue

        if "smoothed_x" in stroke and "smoothed_y" in stroke:
            arc_px = _smoothed_arc_length_px(stroke["smoothed_x"], stroke["smoothed_y"])
        else:
            arc_px = stroke.get("path_length_px", 0.0)

        if arc_px <= 0:
            continue

        total_len_cm += arc_px / px_per_cm
        total_time_s += duration_s

    if total_time_s <= 0:
        return None

    return total_len_cm / total_time_s


# ===========================================================================
# K3 — Micrographia (pressure)
# ===========================================================================

def detect_pressure_support(all_strokes: list["StrokePoint"]) -> bool:
    """
    Return True when hardware provides meaningful pressure variation.

    All-zero pressure or near-constant signal (std < 0.01) indicates the
    device does not support Pointer Events pressure; K3 is then skipped
    entirely (spec §3.5.4.1 footnote).
    """
    if not all_strokes:
        return False
    pressures = np.asarray([pt.p for pt in all_strokes], dtype=float)
    if np.all(pressures == 0.0):
        return False
    if float(np.std(pressures)) < 0.01:
        return False
    return True


def compute_k3_pressure(
    strokes_dict:       dict[int, list["StrokePoint"]],
    sorted_stroke_ids:  list[int],
    pressure_supported: bool,
) -> dict:
    """
    Compute K3: P_avg, P_first_stroke, P_last_stroke.

    Mean pressure per stroke (not a single sample point) reduces sensor
    noise (spec §3.5.4.3, note 3).
    """
    empty = {"P_avg": None, "P_first": None, "P_last": None}
    if not pressure_supported or not sorted_stroke_ids:
        return empty

    all_pressures = [
        pt.p
        for sid in sorted_stroke_ids
        for pt in strokes_dict[sid]
    ]
    if not all_pressures:
        return empty

    p_avg     = float(np.mean(all_pressures))
    first_pts = strokes_dict[sorted_stroke_ids[0]]
    p_first   = float(np.mean([pt.p for pt in first_pts])) if first_pts else None
    last_pts  = strokes_dict[sorted_stroke_ids[-1]]
    p_last    = float(np.mean([pt.p for pt in last_pts]))  if last_pts  else None

    return {"P_avg": p_avg, "P_first": p_first, "P_last": p_last}


# ===========================================================================
# K4 — Hesitation (%ThinkTime)
# ===========================================================================

def compute_k4_think_time(
    strokes_dict:      dict[int, list["StrokePoint"]],
    sorted_stroke_ids: list[int],
    t_noise_ms:        float = K4_NOISE_FILTER_MS,
) -> dict | None:
    """
    Compute K4: percentage of think time (pen-up ratio).

    Definitions (spec §3.5.4.2)::

        T_ink     = Σ (t_end − t_start) per stroke
        T_think   = Σ gap_i  where gap_i > t_noise_ms (500 ms default;
                    Souillard-Mandar et al. 2016)
        T_total   = T_ink + T_think
        %ThinkTime = (T_think / T_total) × 100
    """
    if not sorted_stroke_ids:
        return None

    T_ink: float = 0.0
    for sid in sorted_stroke_ids:
        pts = strokes_dict[sid]
        if len(pts) >= 2:
            T_ink += pts[-1].t - pts[0].t

    T_think: float = 0.0
    for i in range(len(sorted_stroke_ids) - 1):
        current_end = strokes_dict[sorted_stroke_ids[i]][-1].t
        next_start  = strokes_dict[sorted_stroke_ids[i + 1]][0].t
        gap = next_start - current_end
        if gap > t_noise_ms:
            T_think += gap

    T_total = T_ink + T_think
    if T_total <= 0:
        return None

    return {
        "T_ink_ms":       T_ink,
        "T_think_ms":     T_think,
        "T_total_ms":     T_total,
        "pct_think_time": (T_think / T_total) * 100.0,
    }


# ===========================================================================
# K5 — Pre-First Hand Latency (PFHL)
#
# Multi-feature classifier with HIGH-PRIORITY OVERRIDE and audit logging
# ===========================================================================

def _arc_length_px(points: list["StrokePoint"]) -> float:
    """Euclidean arc-length of a stroke in pixels (from raw StrokePoints)."""
    if len(points) < 2:
        return 0.0
    xs = np.array([pt.x for pt in points], dtype=float)
    ys = np.array([pt.y for pt in points], dtype=float)
    return float(np.sum(np.sqrt(np.diff(xs) ** 2 + np.diff(ys) ** 2)))


def _straightness_index(points: list["StrokePoint"]) -> float:
    """
    Straightness index = end-to-end distance / arc-length.

    Range [0, 1]:  1.0 = perfect straight line;  ~0 = closed loop.
    """
    if len(points) < 2:
        return 0.0
    arc = _arc_length_px(points)
    if arc <= 0.0:
        return 0.0
    dx = points[-1].x - points[0].x
    dy = points[-1].y - points[0].y
    return min(math.sqrt(dx * dx + dy * dy) / arc, 1.0)


def _estimate_clock_centre(
    strokes_dict:      dict[int, list["StrokePoint"]],
    sorted_stroke_ids: list[int],
) -> tuple[float, float, float]:
    """
    Estimate (centre_x, centre_y, max_radius_px) from the full drawing.

    Centre estimation strategy
    --------------------------
    A pure bounding-box centre is pulled outward by large peripheral
    strokes (digits drawn at the clock rim) and may place the estimated
    pivot far from where the patient actually started the hands.

    Instead we compute the **centroid of per-stroke midpoints**, giving
    each stroke equal weight regardless of its arc length.  For a typical
    clock drawing this naturally falls near the centre because both short
    hand strokes and longer digit strokes around the perimeter contribute
    one midpoint each.

    ``max_radius_px`` is still derived from the global bounding box to
    represent the full clock radius and normalise radial scores correctly.
    """
    if not sorted_stroke_ids:
        return 0.0, 0.0, 1.0

    # Stroke midpoints (one per stroke) for centre estimation
    mid_x: list[float] = []
    mid_y: list[float] = []
    all_x: list[float] = []
    all_y: list[float] = []

    for sid in sorted_stroke_ids:
        pts = strokes_dict.get(sid, [])
        for pt in pts:
            all_x.append(pt.x)
            all_y.append(pt.y)
        if pts:
            # Midpoint = coordinates of the middle sample in drawing order
            mid_idx = len(pts) // 2
            mid_x.append(pts[mid_idx].x)
            mid_y.append(pts[mid_idx].y)

    if not all_x:
        return 0.0, 0.0, 1.0

    # Centre: mean of stroke midpoints (robust to peripheral stroke bias)
    cx = float(np.mean(mid_x)) if mid_x else (min(all_x) + max(all_x)) / 2.0
    cy = float(np.mean(mid_y)) if mid_y else (min(all_y) + max(all_y)) / 2.0

    # max_radius: from estimated centre to the farthest sampled point
    dists = np.sqrt((np.array(all_x) - cx) ** 2 + (np.array(all_y) - cy) ** 2)
    max_r = float(np.max(dists)) if len(dists) > 0 else 1.0
    return cx, cy, max(max_r, 1.0)


def _score_stroke_as_hand(
    points:        list["StrokePoint"],
    center_x:      float,
    center_y:      float,
    max_arc_px:    float,
    max_radius_px: float,
) -> dict:
    """
    Compute hand-likeness score and component features for one stroke.

    Score = W_LENGTH · F1 + W_STRAIGHT · F2 + W_RADIAL · F3

    F1  Normalised arc-length    [0, 1]  (hands are the longest strokes)
    F2  Straightness index       [0, 1]  (hands are nearly straight)
    F3  Radial origin proximity  [0, 1]  (hands start near the pivot)

    HIGH-PRIORITY OVERRIDE
    ~~~~~~~~~~~~~~~~~~~~~~
    If F2 > 0.90 (nearly straight) AND the stroke's first point is within
    35 % of the clock radius from the centre, the stroke is force-promoted
    to score 1.0.  This rule is evaluated after the base score is computed
    and overrides it unconditionally.

    This prevents short-but-straight hour hands from being missed because
    their F1 score is low relative to longer digit strokes.

    Returns
    -------
    dict with keys: score, f1_length, f2_straight, f3_radial,
                    origin_dist_px, arc_px, override.
    """
    if not points:
        return {
            "score": 0.0, "f1_length": 0.0, "f2_straight": 0.0,
            "f3_radial": 0.0, "origin_dist_px": 0.0,
            "arc_px": 0.0, "override": False,
        }

    arc = _arc_length_px(points)

    # F1 — normalised arc-length
    f1 = float(np.clip(arc / max_arc_px, 0.0, 1.0)) if max_arc_px > 0 else 0.0

    # F2 — straightness
    f2 = _straightness_index(points)

    # F3 — radial origin proximity of first point
    origin_dist = math.sqrt(
        (points[0].x - center_x) ** 2 + (points[0].y - center_y) ** 2
    )
    f3 = float(np.clip(1.0 - origin_dist / max_radius_px, 0.0, 1.0)) \
        if max_radius_px > 0 else 0.5

    base_score = _W_LENGTH * f1 + _W_STRAIGHT * f2 + _W_RADIAL * f3

    # HIGH-PRIORITY OVERRIDE: nearly straight + near-centre first point
    is_near_centre = origin_dist < (_K5_CENTRE_PROXIMITY_RATIO * max_radius_px)
    override       = (f2 > _K5_STRAIGHT_PRIORITY_THRESHOLD) and is_near_centre
    final_score    = 1.0 if override else base_score

    return {
        "score":          round(final_score, 4),
        "f1_length":      round(f1, 4),
        "f2_straight":    round(f2, 4),
        "f3_radial":      round(f3, 4),
        "origin_dist_px": round(origin_dist, 2),
        "arc_px":         round(arc, 2),
        "override":       override,
    }


def _classify_strokes_as_hands(
    strokes_dict:      dict[int, list["StrokePoint"]],
    sorted_stroke_ids: list[int],
) -> tuple[dict[int, float], list[dict]]:
    """
    Score all strokes and return (scores dict, structured audit log).

    The audit log contains one entry per stroke with every feature value,
    the override flag, and the final classification decision.  It is
    surfaced via ``k5_segmentation_log`` in the feature dict so that
    clinical review can trace every hand / digit decision.

    Returns
    -------
    scores : dict[int, float]
    log    : list[dict]
    """
    cx, cy, max_r = _estimate_clock_centre(strokes_dict, sorted_stroke_ids)
    max_arc = max(
        (_arc_length_px(strokes_dict[sid]) for sid in sorted_stroke_ids if strokes_dict.get(sid)),
        default=1.0,
    )

    scores: dict[int, float] = {}
    log:    list[dict]       = []

    for sid in sorted_stroke_ids:
        pts = strokes_dict.get(sid, [])
        if not pts:
            scores[sid] = 0.0
            log.append({
                "stroke_id": sid, "score": 0.0,
                "f1_length": 0.0, "f2_straight": 0.0, "f3_radial": 0.0,
                "origin_dist_px": None, "arc_px": 0.0,
                "override": False, "classified_as_hand": False,
            })
            continue

        detail = _score_stroke_as_hand(pts, cx, cy, max_arc, max_r)
        scores[sid] = detail["score"]
        log.append({
            "stroke_id":          sid,
            "score":              detail["score"],
            "f1_length":          detail["f1_length"],
            "f2_straight":        detail["f2_straight"],
            "f3_radial":          detail["f3_radial"],
            "origin_dist_px":     detail["origin_dist_px"],
            "arc_px":             detail["arc_px"],
            "override":           detail["override"],
            "classified_as_hand": detail["score"] >= _HAND_SCORE_THRESHOLD,
        })

    return scores, log


def _compute_k5_pre_first_hand_latency(
    strokes_dict:      dict[int, list["StrokePoint"]],
    sorted_stroke_ids: list[int],
    flags:             list[str],
) -> tuple[float | None, list[dict]]:
    """
    Compute K5 (PFHL) and return a full segmentation audit log.

    Algorithm
    ---------
    1. Score every stroke with the multi-feature classifier (with override).
    2. Collect strokes whose score >= _HAND_SCORE_THRESHOLD as hands.
    3. Fallback: if 0 hand strokes found, use the 2 longest strokes.
    4. Find the chronologically first hand stroke.
    5. PFHL = t_start(first_hand) - t_start(session).
    6. Clamp to 0.0 and flag DRAWING_ORDER_ANOMALY on negative latency.

    Returns
    -------
    (pfhl_ms, segmentation_log)
        pfhl_ms          : float | None
        segmentation_log : list[dict] — one entry per stroke.
    """
    if not strokes_dict or not sorted_stroke_ids:
        flags.append(K5_SEGMENTATION_FAILED_FLAG)
        return None, []

    # Step 1: Score all strokes
    scores, seg_log = _classify_strokes_as_hands(strokes_dict, sorted_stroke_ids)

    # Step 2: Collect hands
    hand_ids: list[int] = [
        sid for sid in sorted_stroke_ids
        if scores.get(sid, 0.0) >= _HAND_SCORE_THRESHOLD
    ]

    # Step 3: Fallback
    if len(hand_ids) < 1:
        arc_by_sid = {
            sid: _arc_length_px(strokes_dict[sid])
            for sid in sorted_stroke_ids
            if strokes_dict.get(sid)
        }
        candidate_ids = sorted(arc_by_sid, key=arc_by_sid.get, reverse=True)[:2]
        if not candidate_ids:
            flags.append(K5_SEGMENTATION_FAILED_FLAG)
            return None, seg_log
        hand_ids = candidate_ids
        flags.append(K5_FALLBACK_USED_FLAG)
        # Update log entries to reflect the fallback promotion
        for entry in seg_log:
            if entry["stroke_id"] in hand_ids:
                entry["classified_as_hand"]  = True
                entry["fallback_promoted"]   = True

    # Step 4: Chronologically first hand stroke
    def _t_start(sid: int) -> float:
        pts = strokes_dict.get(sid, [])
        return pts[0].t if pts else float("inf")

    first_hand_id  = min(hand_ids, key=_t_start)
    first_hand_pts = strokes_dict[first_hand_id]
    if not first_hand_pts:
        flags.append(K5_SEGMENTATION_FAILED_FLAG)
        return None, seg_log

    t_start_first_hand = first_hand_pts[0].t
    t_session_start    = strokes_dict[sorted_stroke_ids[0]][0].t

    # Step 5: Compute latency
    latency_ms = t_start_first_hand - t_session_start

    # Step 6: Clamp + anomaly flag
    if latency_ms < 0:
        flags.append(DRAWING_ORDER_ANOMALY_FLAG)
        return 0.0, seg_log

    if first_hand_id == sorted_stroke_ids[0]:
        # Patient drew a hand as the very first stroke
        flags.append(DRAWING_ORDER_ANOMALY_FLAG)
        return 0.0, seg_log

    return float(latency_ms), seg_log


# ===========================================================================
# Orchestrator
# ===========================================================================

def extract_all_features(
    raw_strokes:        list["StrokePoint"],
    processed_summary:  dict,
    device_dpi:         float,
    pressure_supported: bool,
) -> dict:
    """
    Orchestrate K1–K5 extraction and return a unified feature dict.

    Dual-trajectory note
    --------------------
    K1 calls ``compute_k1_rms(raw_x, raw_y, device_dpi, t_arr=t_arr)``
    which builds its own stiff SG reference (Trajectory B) from raw
    coordinates.  The raw timestamps (``t_arr``) are extracted from
    ``raw_strokes`` per stroke so the stiff window is computed dynamically
    to span TARGET_STIFF_WINDOW_MS (350 ms) at any device sampling rate
    (60 Hz, 120 Hz, 240 Hz, …).

    K2 calls ``compute_k2_velocity(processed_strokes, device_dpi)`` which
    uses the balanced ``smoothed_x / smoothed_y`` from preprocessing
    (Trajectory A).  The two features consume entirely independent signal
    paths and cannot interfere with each other.

    Returns
    -------
    dict
        API contract keys (unchanged):
            K1_rms_cm, K2_velocity_cms, K3_pressure_avg,
            K3_pressure_decrement, K4_pct_think_time, K5_pfhl_ms, flags.
        Additional key (not in AnalysisResponse schema; for audit/debug):
            k5_segmentation_log : list[dict]
    """
    flags: list[str] = []

    if not raw_strokes:
        return {
            "K1_rms_cm":             None,
            "K2_velocity_cms":       None,
            "K3_pressure_avg":       None,
            "K3_pressure_decrement": None,
            "K4_pct_think_time":     None,
            "K5_pfhl_ms":            None,
            "flags":                 flags,
            "k5_segmentation_log":   [],
        }

    processed_strokes = processed_summary.get("processed_strokes", [])

    # Group raw strokes by ID
    strokes_dict: dict[int, list["StrokePoint"]] = {}
    for pt in raw_strokes:
        strokes_dict.setdefault(pt.id, []).append(pt)
    sorted_stroke_ids = sorted(strokes_dict.keys())

    # -------------------------------------------------------------------
    # K1: RMS tremor — Trajectory B (stiff reference, built inside here)
    # -------------------------------------------------------------------
    # Build a lookup from stroke_id → raw timestamps so compute_k1_rms
    # can derive the device's actual sampling rate and select a stiff
    # window that spans TARGET_STIFF_WINDOW_MS regardless of hardware Hz.
    raw_t_by_stroke: dict[int, list[float]] = {}
    for pt in raw_strokes:
        raw_t_by_stroke.setdefault(pt.id, []).append(pt.t)

    k1_rms_values: list[float] = []
    for stroke in processed_strokes:
        if not stroke.get("eligible_for_kinematics"):
            continue
        stroke_id = stroke.get("stroke_id")
        t_arr = raw_t_by_stroke.get(stroke_id)   # None → fallback to min window
        rms = compute_k1_rms(
            stroke["raw_x"],
            stroke["raw_y"],
            device_dpi,
            t_arr=t_arr,
        )
        if rms is not None:
            k1_rms_values.append(rms)

    k1_rms_cm: float | None = (
        float(np.mean(k1_rms_values)) if k1_rms_values else None
    )

    # -------------------------------------------------------------------
    # K2: Velocity — Trajectory A (balanced SG from preprocessing)
    # -------------------------------------------------------------------
    k2_velocity_cms = compute_k2_velocity(processed_strokes, device_dpi)

    # -------------------------------------------------------------------
    # K3: Pressure
    # -------------------------------------------------------------------
    if not pressure_supported:
        flags.append(PRESSURE_NOT_SUPPORTED_FLAG)

    k3_result    = compute_k3_pressure(strokes_dict, sorted_stroke_ids, pressure_supported)
    k3_avg       = k3_result["P_avg"]
    k3_decrement: float | None = None
    if k3_result["P_first"] is not None and k3_result["P_last"] is not None:
        if k3_result["P_first"] > 0:
            k3_decrement = k3_result["P_last"] / k3_result["P_first"]

    # -------------------------------------------------------------------
    # K4: %ThinkTime
    # -------------------------------------------------------------------
    k4_result    = compute_k4_think_time(strokes_dict, sorted_stroke_ids)
    k4_pct_think = k4_result["pct_think_time"] if k4_result is not None else None

    # -------------------------------------------------------------------
    # K5: PFHL — multi-feature classifier with override + audit log
    # -------------------------------------------------------------------
    k5_pfhl_ms, seg_log = _compute_k5_pre_first_hand_latency(
        strokes_dict, sorted_stroke_ids, flags
    )
    if k5_pfhl_ms is None and K5_SEGMENTATION_FAILED_FLAG not in flags:
        flags.append(K5_SEGMENTATION_FAILED_FLAG)

    return {
        "K1_rms_cm":             k1_rms_cm,
        "K2_velocity_cms":       k2_velocity_cms,
        "K3_pressure_avg":       k3_avg,
        "K3_pressure_decrement": k3_decrement,
        "K4_pct_think_time":     k4_pct_think,
        "K5_pfhl_ms":            k5_pfhl_ms,
        "flags":                 flags,
        # Audit log: not part of AnalysisResponse schema; consumed by
        # any diagnostic route or logging middleware that wants it.
        "k5_segmentation_log":   seg_log,
    }