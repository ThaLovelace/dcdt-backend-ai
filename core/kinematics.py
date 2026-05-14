"""
kinematics.py
-------------
Kinematic feature extraction (K1–K5) for the dCDT analysis pipeline.

Each public function computes one biomarker family and returns None when
the data are insufficient or the hardware does not provide the required
sensor signal.  The orchestrator ``extract_all_features`` calls them in
order and assembles the final feature dict consumed by ``inference.py``.

K1 Dual-Trajectory Architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
K1 tremor is measured as RMS( raw − Trajectory B ) where Trajectory B
is the "stiff" reference (350 ms window, poly=2) built in preprocessing.
This correctly isolates tremor oscillations from intended movement.
Trajectory A (50 ms, poly=3) is used only for K2 velocity.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from models.schemas import StrokePoint

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

K4_NOISE_FILTER_MS: float = 500.0
DRAWING_ORDER_ANOMALY_FLAG   = "DRAWING_ORDER_ANOMALY"
PRESSURE_NOT_SUPPORTED_FLAG  = "PRESSURE_NOT_SUPPORTED"
K5_SEGMENTATION_FAILED_FLAG  = "K5_SEGMENTATION_FAILED"
K5_FALLBACK_USED_FLAG        = "K5_FALLBACK_LONGEST_STROKES"


# ---------------------------------------------------------------------------
# K1 — Tremor (RMS deviation from Trajectory B)
# ---------------------------------------------------------------------------

def compute_k1_rms(
    raw_x:    list[float],
    raw_y:    list[float],
    stiff_x:  list[float],
    stiff_y:  list[float],
    device_dpi: float,
) -> float | None:
    """
    Compute K1: per-stroke RMS deviation of raw from Trajectory B (stiff reference).

    Dual-Trajectory Architecture (spec §3.5.4.1)::

        RMS_px  = sqrt( (1/N) * Σ [(xi − x̂B_i)² + (yi − ŷB_i)²] )
        RMS_cm  = RMS_px / (device_dpi / 2.54)

    Trajectory B is built with a 350 ms window and polyorder=2 so it
    follows the intended drawing direction without bending into tremor
    oscillations (4–8 Hz).  Subtracting raw from this stiff reference
    correctly isolates the tremor component.

    Parameters
    ----------
    raw_x, raw_y:
        Original pixel coordinates captured from the canvas.
    stiff_x, stiff_y:
        Trajectory B — stiff reference coordinates (same length as raw).
    device_dpi:
        Device screen resolution in dots per inch.

    Returns
    -------
    float
        RMS deviation in centimetres.
    None
        Returned when any guard condition is triggered:
        * ``len(raw_x) != len(stiff_x)`` — array length mismatch.
        * ``len(raw_x) == 0`` — empty stroke.
        * ``device_dpi <= 0`` — invalid DPI.

    Raises
    ------
    ValueError
        If ``len(raw_x) != len(stiff_x)`` — indicates a bug upstream.
    """
    if device_dpi <= 0:
        return None

    if len(raw_x) == 0:
        return None

    # Guard: 1-to-1 mapping requirement (raw vs Trajectory B)
    if len(raw_x) != len(stiff_x) or len(raw_y) != len(stiff_y):
        raise ValueError(
            f"Array length mismatch in compute_k1_rms: "
            f"raw=({len(raw_x)}, {len(raw_y)}) "
            f"stiff=({len(stiff_x)}, {len(stiff_y)}). "
            "Down-sampling or point deletion must never be applied."
        )

    raw_x_arr  = np.asarray(raw_x,   dtype=float)
    raw_y_arr  = np.asarray(raw_y,   dtype=float)
    stiff_x_arr = np.asarray(stiff_x, dtype=float)
    stiff_y_arr = np.asarray(stiff_y, dtype=float)

    # RMS deviation between raw and Trajectory B
    sq_dev  = (raw_x_arr - stiff_x_arr) ** 2 + (raw_y_arr - stiff_y_arr) ** 2
    rms_px  = float(np.sqrt(np.mean(sq_dev)))

    px_per_cm = device_dpi / 2.54
    return rms_px / px_per_cm


# ---------------------------------------------------------------------------
# K2 — Bradykinesia (average velocity from Trajectory A path length)
# ---------------------------------------------------------------------------

def _arc_length_px(points: list["StrokePoint"]) -> float:
    """
    Euclidean arc-length of a raw stroke in pixels.

    Used by K5 fallback when the classifier cannot identify any hand strokes;
    the two longest strokes (by raw arc-length) are promoted as candidates.
    """
    if len(points) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(points)):
        dx = points[i].x - points[i - 1].x
        dy = points[i].y - points[i - 1].y
        total += math.sqrt(dx * dx + dy * dy)
    return total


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
    Compute K2: mean drawing velocity across all kinematic-eligible strokes.

    Uses ``path_length_px`` which is pre-computed from **Trajectory A**
    (smoothed coordinates) in preprocessing to prevent tremor inflation
    (spec §3.5.4.2).

    Formula::

        total_length_cm = Σ path_length_px / px_per_cm
        total_time_s    = Σ duration_ms / 1000
        velocity        = total_length_cm / total_time_s   [cm/s]

    Parameters
    ----------
    processed_strokes:
        List of stroke summaries from ``preprocessing.process_strokes``.
        Only strokes with ``eligible_for_kinematics == True`` contribute.
    device_dpi:
        Device screen resolution in dots per inch.

    Returns
    -------
    float
        Average velocity in cm/s.
    None
        Returned when ``total_time_s <= 0`` or ``device_dpi <= 0``.
    """
    if device_dpi <= 0:
        return None

    px_per_cm    = device_dpi / 2.54
    total_len_cm = 0.0
    total_time_s = 0.0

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


# ---------------------------------------------------------------------------
# K3 — Micrographia (pressure)
# ---------------------------------------------------------------------------

def detect_pressure_support(all_strokes: list["StrokePoint"]) -> bool:
    """
    Determine whether the hardware provides meaningful pressure data.

    A constant pressure value (std < 0.01) or all-zero pressure indicates
    that the device does not support the Pointer Events pressure API and
    K3 should be skipped entirely (spec §3.5.4.1 footnote).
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
    Compute K3 pressure variables: P_avg, P_first_stroke, P_last_stroke.

    ``P_first_stroke`` and ``P_last_stroke`` are the **mean pressure
    over all points in the first and last stroke respectively** — never
    a single data point — to reduce the effect of sensor noise
    (spec §3.5.4.3, note 3).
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

    p_avg   = float(np.mean(all_pressures))

    first_pts = strokes_dict[sorted_stroke_ids[0]]
    p_first   = float(np.mean([pt.p for pt in first_pts])) if first_pts else None

    last_pts  = strokes_dict[sorted_stroke_ids[-1]]
    p_last    = float(np.mean([pt.p for pt in last_pts])) if last_pts else None

    return {"P_avg": p_avg, "P_first": p_first, "P_last": p_last}


# ---------------------------------------------------------------------------
# K4 — Hesitation (%ThinkTime)
# ---------------------------------------------------------------------------

def compute_k4_think_time(
    strokes_dict:      dict[int, list["StrokePoint"]],
    sorted_stroke_ids: list[int],
    t_noise_ms:        float = K4_NOISE_FILTER_MS,
) -> dict | None:
    """
    Compute K4: percentage of think time (pen-up ratio).

    Definitions (spec §3.5.4.2)::

        T_ink   = Σ (t_end − t_start) for every stroke
        T_think = Σ gap_i  where gap_i > t_noise_ms (strictly greater)
        T_total = T_ink + T_think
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

    pct_think = (T_think / T_total) * 100.0

    return {
        "T_ink_ms":       T_ink,
        "T_think_ms":     T_think,
        "T_total_ms":     T_total,
        "pct_think_time": pct_think,
    }


# ---------------------------------------------------------------------------
# K5 — Pre-First Hand Latency (PFHL)
# ---------------------------------------------------------------------------

def _compute_bounding_box(
    points: list["StrokePoint"],
) -> tuple[float, float, float, float]:
    """Return (min_x, max_x, min_y, max_y) over the given points."""
    min_x = min(pt.x for pt in points)
    max_x = max(pt.x for pt in points)
    min_y = min(pt.y for pt in points)
    max_y = max(pt.y for pt in points)
    return min_x, max_x, min_y, max_y


def _stroke_is_clock_hand(
    points:           list["StrokePoint"],
    center_x:         float,
    center_y:         float,
    clock_radius:     float,
    canvas_diagonal:  float,
) -> bool:
    """
    Multi-gate clock-hand classifier (spec §3.5.4.4, revised).

    The previous implementation used centroid proximity, centre-zone pass-
    through, and arc length as its three features.  All three of those signals
    are ambiguous when applied to the clock face circle: the circle's centroid
    sits at the canvas centre, at least one point on its circumference passes
    through the centre zone, and its full circumference far exceeds the arc-
    length threshold.  The result was systematic misclassification of the clock
    face as a clock hand, producing a spurious DRAWING_ORDER_ANOMALY and
    failing the entire K5 calculation.

    Revised architecture
    --------------------
    The key insight is that a clock face circle and a clock hand differ
    fundamentally in *shape*, not just size or position.  A hand is a nearly
    straight line segment anchored at the clock's hub; a circle is a closed
    curve whose start and end points are identical.  The revision encodes shape
    directly through a ``straightness ratio`` (endpoint displacement / arc
    length) and replaces the ambiguous centroid vote with an endpoint proximity
    vote that tests whether one *end* of the stroke is near the clock's pivot.

    Decision pipeline
    -----------------

    Gate 1 — Absolute length exclusion (unchanged from previous):
        arc_length < 0.04 × canvas_diagonal  →  DIGIT immediately.
        Eliminates accidental pen-down artefacts before any geometry is
        computed.

    Gate 2 — Straightness hard exclusion (new):
        Compute::

            displacement = distance(points[0], points[-1])
            straightness = displacement / arc_length          (clamped to [0, 1])

        If straightness < 0.25  →  DIGIT immediately.

        A complete clock-face circle scores ≈ 0.0 (endpoints identical).
        Digits curve and loop back, scoring ≈ 0.05–0.20.
        A clock hand, even a tremor-affected one, scores ≈ 0.75–1.0.
        The 0.25 threshold provides a generous margin for severely shaky
        strokes while still catching every closed or nearly-closed curve.

        This single gate is sufficient to eliminate the clock-face
        misclassification regardless of how the other features vote.

    Scored features (0–3 votes, majority ≥ 2 required):

    Feature A — Endpoint proximity to clock centre (new):
        min(distance(start, centre), distance(end, centre)) ≤ 0.20 × clock_radius
        →  hand_vote.

        Clock hands are anchored at the hub; the minute or hour hand must
        start (or end) very close to the centre pivot.  Neither the clock face
        nor any digit has an endpoint near the canvas centre.

    Feature B — Straightness score (continuous version of Gate 2):
        straightness ≥ 0.75  →  hand_vote.
        Provides a second linearity signal that is independent of position.
        The same ratio already computed for Gate 2 is reused — no extra work.

    Feature C — Bounding-box aspect ratio (new):
        long_side / short_side ≥ 1.8  →  hand_vote.

        Clock hands span a large distance in one axis relative to the other.
        Digits and circles occupy roughly square bounding boxes.

        Edge case: if short_side < 5 px (a stroke drawn almost perfectly
        vertically or horizontally) the ratio is ill-conditioned.  In that
        case Feature C abstains (neutral vote) rather than forcing a false
        DIGIT classification.

    Strong-hand override (replaces old centre-pass + arc override):
        Feature A fires  AND  straightness ≥ 0.80  →  HAND immediately.

        These two conditions together are near-certain identification: the
        stroke is straight AND one endpoint is at the pivot.  The old override
        (centre-zone pass-through + long arc) fired on the clock face; this
        one cannot, because the circle fails straightness ≥ 0.80.

    Majority vote:
        hand_votes ≥ 2 of 3  →  HAND; otherwise  →  DIGIT.
        Feature C may abstain without penalty.

    Parameters
    ----------
    points:
        Raw points of one stroke, in drawing order.
    center_x, center_y:
        Canvas centre coordinates (canvas_width / 2, canvas_height / 2).
    clock_radius:
        Estimated radius of the clock face in pixels.  Derived from canvas
        dimensions by the caller as ``0.40 × min(canvas_width, canvas_height)``.
        Used exclusively for the Feature A endpoint-proximity test.
    canvas_diagonal:
        True canvas diagonal in pixels (``sqrt(w² + h²)``).  Used for the
        arc-length gate thresholds.

    Returns
    -------
    bool
        ``True`` if the stroke is classified as a clock hand, ``False`` if
        it is classified as a digit, arc, or other non-hand element.
    """
    if not points:
        return False

    # ------------------------------------------------------------------
    # Geometry pre-computation (shared across gates and features)
    # ------------------------------------------------------------------

    # Arc length — cumulative Euclidean distance between consecutive points.
    arc_px = 0.0
    for i in range(1, len(points)):
        dx = points[i].x - points[i - 1].x
        dy = points[i].y - points[i - 1].y
        arc_px += math.sqrt(dx * dx + dy * dy)

    # Displacement — straight-line distance from first to last point.
    # Represents how far the pen actually "travelled" across the canvas,
    # ignoring any curvature along the way.
    disp_dx = points[-1].x - points[0].x
    disp_dy = points[-1].y - points[0].y
    displacement = math.sqrt(disp_dx * disp_dx + disp_dy * disp_dy)

    # Straightness ratio ∈ [0, 1].
    # 1.0 = perfectly straight; 0.0 = closed curve (start == end).
    # Guard against zero arc_px (single-point stroke handled above via `not points`,
    # but a stroke of two identical points would give arc_px == 0).
    straightness = displacement / arc_px if arc_px > 0.0 else 0.0

    # ------------------------------------------------------------------
    # Gate 1 — Absolute length exclusion
    # ------------------------------------------------------------------
    # Tiny artefacts (accidental taps, pen-hover events that leaked through)
    # are eliminated immediately.  0.04 × canvas_diagonal is ~45 px on an
    # 800 × 800 canvas — well below any intentional hand stroke.
    if arc_px < 0.04 * canvas_diagonal:
        return False

    # ------------------------------------------------------------------
    # Gate 2 — Straightness hard exclusion  (the clock-face killer)
    # ------------------------------------------------------------------
    # A clock face circle: endpoints nearly identical  →  straightness ≈ 0.0.
    # Digits (8, 6, 0, …): curve back on themselves  →  straightness ≈ 0.05–0.20.
    # Clock hands: nearly straight lines            →  straightness ≈ 0.75–1.0.
    # Threshold of 0.25 gives generous margin for shaky drawing while
    # eliminating every closed or near-closed curve.
    if straightness < 0.25:
        return False

    # ------------------------------------------------------------------
    # Feature A — Endpoint proximity to clock centre
    # ------------------------------------------------------------------
    # A clock hand must be anchored at the hub.  Test both endpoints and
    # take the closer one; either the "tail" (start) or "tip-to-pivot"
    # (end) direction of drawing is accepted.
    dist_start = math.sqrt(
        (points[0].x - center_x) ** 2 + (points[0].y - center_y) ** 2
    )
    dist_end = math.sqrt(
        (points[-1].x - center_x) ** 2 + (points[-1].y - center_y) ** 2
    )
    min_endpoint_dist = min(dist_start, dist_end)

    # 0.20 × clock_radius is the acceptance zone at the pivot.
    # For a 160 px radius clock this is 32 px — tight enough to exclude
    # digits but forgiving of imprecise drawing.
    fa_hand: bool = min_endpoint_dist <= 0.20 * clock_radius

    # ------------------------------------------------------------------
    # Feature B — Straightness score (continuous reuse of Gate 2 value)
    # ------------------------------------------------------------------
    # The same ratio already computed for Gate 2.  Here it is used as a
    # scored feature rather than a binary gate.  Threshold 0.75 accepts
    # moderately curved hand strokes while rejecting partial arcs.
    fb_hand: bool = straightness >= 0.75

    # ------------------------------------------------------------------
    # Feature C — Bounding-box aspect ratio
    # ------------------------------------------------------------------
    # Clock hands are elongated; digits and circles are compact.
    # Compute bounding box extents and derive the elongation ratio.
    min_x = min(pt.x for pt in points)
    max_x = max(pt.x for pt in points)
    min_y = min(pt.y for pt in points)
    max_y = max(pt.y for pt in points)
    bbox_w = max_x - min_x
    bbox_h = max_y - min_y

    long_side  = max(bbox_w, bbox_h)
    short_side = min(bbox_w, bbox_h)

    # Abstain when the short side is near-zero (stroke drawn along a single
    # axis — perfectly vertical or perfectly horizontal hand).  In this
    # degenerate case the ratio is ill-conditioned; forcing a vote would
    # produce a false DIGIT classification for a legitimately straight hand.
    fc_hand: bool | None
    if short_side < 5.0:
        fc_hand = None  # abstain — degenerate bbox, no vote cast
    elif long_side / short_side >= 1.8:
        fc_hand = True
    else:
        fc_hand = False

    # ------------------------------------------------------------------
    # Strong-hand override
    # ------------------------------------------------------------------
    # Feature A (endpoint at pivot) AND high straightness together
    # constitute near-certain identification.  This replaces the old
    # "centre-zone pass-through + long arc" override that incorrectly
    # fired on the clock face circle.
    if fa_hand and straightness >= 0.80:
        return True

    # ------------------------------------------------------------------
    # Feature A hard requirement for long strokes
    # ------------------------------------------------------------------
    # A clock hand is geometrically defined by being anchored at the hub.
    # Any stroke long enough to plausibly be a hand (arc ≥ 0.10 × diagonal)
    # but whose nearest endpoint is NOT near the pivot must be a digit, a
    # partial arc, or a clock-face element drawn away from centre.
    #
    # Without this guard, a long diagonal digit stroke (e.g. the numeral
    # "1" drawn across the clock face) scores FB=Y and FC=Y for a 2/3
    # majority and is incorrectly promoted as a hand even though neither
    # of its endpoints is anywhere near the clock's centre pivot.
    #
    # Real-data evidence: "Dataset-3" strokes of ~115 px displacement,
    # drawn at x≈170–272, y≈87–143 on a 600×600 canvas (CX=300, CY=300),
    # failed FA (nearest endpoint ~133 px from centre, hub zone 48 px) but
    # passed FB+FC → false HAND.  Making FA mandatory for long strokes
    # eliminates this class of false positive with no collateral damage to
    # genuine hand detection (hands always satisfy FA by definition).
    if arc_px >= 0.10 * canvas_diagonal and not fa_hand:
        return False

    # ------------------------------------------------------------------
    # Majority vote  (hand_votes ≥ 2 of up to 3)
    # ------------------------------------------------------------------
    # Feature C may abstain without penalty; the vote pool shrinks to 2
    # in that case (requiring both A and B to agree for a HAND result).
    hand_votes = sum([
        1 if fa_hand          else 0,
        1 if fb_hand          else 0,
        1 if fc_hand is True  else 0,
    ])
    return hand_votes >= 2


def _compute_k5_pre_first_hand_latency(
    strokes_dict:      dict[int, list["StrokePoint"]],
    sorted_stroke_ids: list[int],
    flags:             list[str],
    canvas_width:      float = 800.0,
    canvas_height:     float = 800.0,
) -> tuple[float | None, list[dict]]:
    """
    Compute K5: time between the last digit stroke and the first hand stroke.

    BUG-01 FIX: Added ``canvas_width`` and ``canvas_height`` parameters.
    The clock centre and threshold_radius are now derived from the canvas
    dimensions rather than the bounding box of the drawn strokes.  When
    strokes are sparse (e.g. only a few digits drawn near one corner), the
    old bounding-box centre and radius were grossly wrong, causing every
    stroke to be classified as a digit and producing K5_SEGMENTATION_FAILED.

    BUG-06 FIX: Drawing-order anomaly check is now performed BEFORE the
    segmentation-failed guard.  Previously, a failed segmentation would
    short-circuit the function before the DRAWING_ORDER_ANOMALY flag could
    be appended.  The corrected ordering is:
        1. Classify all strokes
        2. Check drawing order (hand drawn before digits → anomaly)
        3. Attempt fallback if no hand detected
        4. Append K5_SEGMENTATION_FAILED only as a last resort

    Returns a tuple of (latency_ms, seg_log) for compatibility with the
    audit-log contract expected by the orchestrator and any diagnostic routes.
    """
    seg_log: list[dict] = []

    if not strokes_dict or not sorted_stroke_ids:
        flags.append(K5_SEGMENTATION_FAILED_FLAG)
        return None, seg_log

    all_points: list["StrokePoint"] = [
        pt
        for sid in sorted_stroke_ids
        for pt in strokes_dict[sid]
    ]
    if not all_points:
        flags.append(K5_SEGMENTATION_FAILED_FLAG)
        return None, seg_log

    # BUG-01 FIX: Use canvas centre (fixed) instead of bounding-box centre
    # (variable). Canvas centre is always the geometric centre of the clock
    # face regardless of how many strokes the patient has drawn so far.
    center_x = canvas_width / 2.0
    center_y = canvas_height / 2.0

    canvas_diagonal = math.sqrt(canvas_width ** 2 + canvas_height ** 2)

    # clock_radius: estimated radius of the drawn clock face.
    # Patients are instructed to fill the canvas, so the clock face is
    # conventionally ~80% of the shorter canvas dimension, giving a radius
    # of ~40% of that dimension.  A hard floor of 50 px guards against
    # degenerate canvas sizes in automated test fixtures.
    # This value is used exclusively by Feature A (endpoint proximity to
    # the clock's centre pivot) in _stroke_is_clock_hand().
    clock_radius = max(0.40 * min(canvas_width, canvas_height), 50.0)

    classifications: list[tuple[int, bool, float, float]] = []
    for sid in sorted_stroke_ids:
        pts = strokes_dict[sid]
        if not pts:
            continue
        t_start = pts[0].t
        t_end   = pts[-1].t
        is_hand = _stroke_is_clock_hand(
            pts, center_x, center_y, clock_radius, canvas_diagonal
        )
        classifications.append((sid, is_hand, t_start, t_end))
        seg_log.append({
            "stroke_id":          sid,
            "classified_as_hand": is_hand,
            "fallback_promoted":  False,
        })

    if not classifications:
        flags.append(K5_SEGMENTATION_FAILED_FLAG)
        return None, seg_log

    # BUG-06 FIX: Resolve hand/digit index sets BEFORE checking for
    # segmentation failure so that DRAWING_ORDER_ANOMALY can be raised
    # even when the normal hand-detection path fails.
    hand_indices  = [i for i, (_, is_hand, _, _) in enumerate(classifications) if is_hand]
    digit_indices = [i for i, (_, is_hand, _, _) in enumerate(classifications) if not is_hand]

    # BUG-06 FIX: Check drawing order anomaly (hand drawn before all digits)
    # BEFORE falling through to the segmentation-failed path.
    if hand_indices and digit_indices:
        first_hand_idx  = min(hand_indices)
        first_digit_idx = min(digit_indices)
        if first_hand_idx < first_digit_idx:
            # Clock hand was drawn before any digit → drawing order anomaly
            flags.append(DRAWING_ORDER_ANOMALY_FLAG)
            return 0.0, seg_log

    first_hand_index: int | None = hand_indices[0] if hand_indices else None

    # Fallback: use the two longest strokes when no hand was detected.
    # If arc lengths are tied (e.g. all zero in degenerate test data),
    # break ties by centroid proximity to canvas centre so the geometrically
    # central stroke is promoted rather than an arbitrary one.
    if first_hand_index is None:
        def _sort_key(sid: int):
            pts = strokes_dict[sid]
            arc = _arc_length_px(pts)
            if pts:
                cx = sum(pt.x for pt in pts) / len(pts)
                cy = sum(pt.y for pt in pts) / len(pts)
                dist = math.sqrt((cx - center_x) ** 2 + (cy - center_y) ** 2)
            else:
                dist = float("inf")
            # Primary: longer arc; secondary: closer to centre (negate dist)
            return (arc, -dist)

        arc_by_sid = {
            sid: _arc_length_px(strokes_dict[sid])
            for sid in sorted_stroke_ids
            if strokes_dict.get(sid)
        }
        candidate_ids = sorted(arc_by_sid, key=_sort_key, reverse=True)[:2]
        if not candidate_ids:
            flags.append(K5_SEGMENTATION_FAILED_FLAG)
            return None, seg_log

        # Append the fallback flag; K5_SEGMENTATION_FAILED must NOT be
        # appended on this path — the fallback is a valid recovery.
        # The old code fell through to the t_digit_end search with
        # classifications still containing is_hand=False for promoted
        # strokes, so t_digit_end was always None and the failure flag
        # was appended even though a hand candidate had been found.
        flags.append(K5_FALLBACK_USED_FLAG)

        # Patch seg_log for the audit trail.
        candidate_id_set = set(candidate_ids)
        for entry in seg_log:
            if entry["stroke_id"] in candidate_id_set:
                entry["classified_as_hand"] = True
                entry["fallback_promoted"]  = True

        # CRITICAL FIX: rebuild classifications so the t_digit_end backward
        # scan sees promoted strokes as is_hand=True.  Without this, every
        # promoted stroke still has is_hand=False in the tuple, the scan
        # finds no digit boundary, t_digit_end stays None, and
        # K5_SEGMENTATION_FAILED is appended despite a hand being found.
        classifications = [
            (sid, True if sid in candidate_id_set else is_hand, t_s, t_e)
            for sid, is_hand, t_s, t_e in classifications
        ]

        # Re-derive hand_indices and first_hand_index from the patched list.
        hand_indices = [
            i for i, (_, is_hand, _, _) in enumerate(classifications) if is_hand
        ]
        first_hand_index = hand_indices[0] if hand_indices else None

    if first_hand_index is None:
        flags.append(K5_SEGMENTATION_FAILED_FLAG)
        return None, seg_log

    # PFHL = t_hand_start − t_digit_end
    # where t_hand_start is the timestamp of the FIRST point of the first
    # classified hand stroke, and t_digit_end is the timestamp of the LAST
    # point of the last digit stroke that precedes it in drawing order.
    t_hand_start = classifications[first_hand_index][2]   # t_start of first hand stroke

    t_digit_end: float | None = None
    for idx in range(first_hand_index - 1, -1, -1):
        _, is_hand, _, t_end = classifications[idx]
        if not is_hand:
            t_digit_end = t_end   # t_end of last digit stroke before first hand
            break

    if t_digit_end is None:
        # No digit precedes the first hand in drawing order — genuine failure.
        flags.append(K5_SEGMENTATION_FAILED_FLAG)
        return None, seg_log

    latency_ms = t_hand_start - t_digit_end  # PFHL = t_hand_start − t_digit_end

    if latency_ms < 0:
        # Negative latency means hand was drawn before the digit that precedes
        # it in time — a drawing-order anomaly caught at the latency stage.
        flags.append(DRAWING_ORDER_ANOMALY_FLAG)
        return 0.0, seg_log

    return float(latency_ms), seg_log


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def extract_all_features(
    raw_strokes:        list["StrokePoint"],
    processed_summary:  dict,
    device_dpi:         float,
    pressure_supported: bool,
    canvas_width:       float = 800.0,
    canvas_height:      float = 800.0,
) -> dict:
    """
    Orchestrate K1–K5 extraction and return a unified feature dict.

    K1 now uses ``stiff_x`` / ``stiff_y`` (Trajectory B) from
    ``processed_summary`` as the reference for RMS tremor measurement.
    K2 uses ``path_length_px`` which is pre-computed from Trajectory A.

    BUG-01 FIX: ``canvas_width`` and ``canvas_height`` are forwarded to
    ``_compute_k5_pre_first_hand_latency`` so the K5 classifier can use
    the true canvas dimensions rather than the stroke bounding box.

    BUG-02 FIX: ``sorted_stroke_ids`` is now sorted by the timestamp of
    each stroke's first point (``strokes_dict[sid][0].t``) rather than
    by raw stroke ID.  Apple Pencil stroke IDs are not guaranteed to be
    monotonically ordered by draw time, which previously caused P_first
    and P_last to be assigned to the wrong strokes and inverted the K3
    decrement ratio logic.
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

    # --- Group raw strokes by ID ----------------------------------------
    strokes_dict: dict[int, list["StrokePoint"]] = {}
    for pt in raw_strokes:
        strokes_dict.setdefault(pt.id, []).append(pt)

    # BUG-02 FIX: Sort stroke IDs by the timestamp of each stroke's first
    # point, not by the numeric stroke ID.  On Apple Pencil, stroke IDs
    # are not guaranteed to reflect drawing order; sorting by t ensures
    # that P_first and P_last in compute_k3_pressure() refer to the
    # chronologically first and last strokes respectively.
    sorted_stroke_ids = sorted(
        strokes_dict.keys(),
        key=lambda sid: strokes_dict[sid][0].t
    )

    # --- K1: RMS tremor (raw vs Trajectory B / stiff reference) ---------
    k1_rms_values: list[float] = []
    for stroke in processed_strokes:
        if not stroke.get("eligible_for_kinematics"):
            continue
        try:
            rms = compute_k1_rms(
                stroke["raw_x"],
                stroke["raw_y"],
                stroke["stiff_x"],   # Trajectory B — stiff reference
                stroke["stiff_y"],
                device_dpi,
            )
            if rms is not None:
                k1_rms_values.append(rms)
        except ValueError as exc:
            flags.append(f"K1_ARRAY_MISMATCH: {exc}")

    k1_rms_cm: float | None = (
        float(np.mean(k1_rms_values)) if k1_rms_values else None
    )

    # --- K2: Velocity (path_length already from Trajectory A) -----------
    k2_velocity_cms = compute_k2_velocity(processed_strokes, device_dpi)

    # --- K3: Pressure ---------------------------------------------------
    if not pressure_supported:
        flags.append(PRESSURE_NOT_SUPPORTED_FLAG)

    # BUG-02 FIX: sorted_stroke_ids now sorted by timestamp (above).
    # compute_k3_pressure uses sorted_stroke_ids[0] as P_first and [-1]
    # as P_last, so the correct chronological order is essential here.
    k3_result   = compute_k3_pressure(strokes_dict, sorted_stroke_ids, pressure_supported)
    k3_avg      = k3_result["P_avg"]
    k3_decrement: float | None = None
    if k3_result["P_first"] is not None and k3_result["P_last"] is not None:
        if k3_result["P_first"] > 0:
            # BUG-02 FIX: ratio = P_last / P_first (confirmed correct formula).
            # A ratio < 0.70 means the patient pressed lighter at the end
            # (fatigue). This formula was correct; the real bug was the
            # unsorted stroke IDs above causing P_first/P_last to be swapped.
            k3_decrement = k3_result["P_last"] / k3_result["P_first"]

    # --- K4: %ThinkTime -------------------------------------------------
    k4_result       = compute_k4_think_time(strokes_dict, sorted_stroke_ids)
    k4_pct_think    = k4_result["pct_think_time"] if k4_result is not None else None

    # --- K5: PFHL -------------------------------------------------------
    # BUG-01 FIX: Forward canvas dimensions to the K5 function.
    k5_pfhl_ms, seg_log = _compute_k5_pre_first_hand_latency(
        strokes_dict, sorted_stroke_ids, flags,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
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
        "k5_segmentation_log":   seg_log,
    }