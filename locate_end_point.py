"""Trace both white lane markings in the metric, uninflated bird's-eye view."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from constants import (LANE_WIDTH_M, METERS_PER_PIXEL as MPP, PLAN_HORIZON_M,
                       START_POINT)


@dataclass(frozen=True)
class Lane:
    # Horizontal position (in pixels) indexed by grid row. The fit goes
    # through gaps in dashed lines, but is only trusted up to end_row.
    center: np.ndarray
    half_width: np.ndarray
    end_row: int
    width_m: float
    fit_error_m: float

    @property
    def endpoint(self):
        return (float(self.center[self.end_row]), self.end_row)


def _markings(bev):
    # Discard isolated asphalt highlights before sampling across the lane.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(bev, connectivity=8)
    good = (stats[:, cv2.CC_STAT_AREA] >= 23) & (stats[:, cv2.CC_STAT_HEIGHT] >= 10)
    good[0] = False
    step = max(1, round(0.25 / MPP))
    rows = np.arange(START_POINT[1] - step, 0, -step)
    mask = good[labels[rows]]
    transitions = np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    idx, starts = np.nonzero(transitions == 1)
    ends = np.nonzero(transitions == -1)[1]
    valid = (ends - starts) * MPP <= 0.48
    candidates = [[] for _ in rows]
    for i, x in zip(idx[valid], (starts[valid] + ends[valid] - 1) * 0.5):
        candidates[i].append((x - START_POINT[0]) * MPP)
    return zip((START_POINT[1] - rows) * MPP, candidates)


def _track(bev):
    # Work outward from the car. Follow the predicted position of each
    # marking, never the midpoint of a gap between two unrelated lanes.
    observations, pairs = [], []
    last_s, last_x, slope = 0.0, 0.0, 0.0
    width = LANE_WIDTH_M
    for s, xs in _markings(bev):
        gap = s - last_s
        if gap > (12.0 if not observations else 8.0):
            break
        if not xs:
            continue
        predicted = last_x + slope * gap
        across = math.hypot(1.0, slope)
        span = width * across
        gate = min(0.46 * span, 0.55 + 0.22 * gap) if observations else 0.48 * span
        left = min(xs, key=lambda x: abs(x - predicted + span/2))
        right = min(xs, key=lambda x: abs(x - predicted - span/2))
        dl, dr = abs(left - predicted + span/2), abs(right - predicted - span/2)
        if min(dl, dr) > gate:
            continue
        if max(dl, dr) <= gate and 0.78 * span < right - left < 1.25 * span:
            center = 0.5 * (left + right)
            pairs.append((right - left) / across)
            width += 0.12 * (pairs[-1] - width)
            side = 0
        else:
            # One stripe can carry the estimate through a short occlusion.
            side = -1 if dl < dr else 1
            center = (left if side == -1 else right) - side * span/2

        if observations:
            # Estimate heading over several samples, not a single pixel jump.
            old = observations[max(0, len(observations) - 10)]
            if s - old[0] >= 1.0:
                measured = (center - old[1]) / (s - old[0])
                slope += 0.35 * (measured - slope)
            if abs(slope) > 1.1:
                break
        observations.append((s, center, side))
        last_s, last_x = s, center

    if len(observations) < 16 or last_s < 11.0 or last_s - observations[0][0] < 7.0:
        raise ValueError("Insufficient lane markings ahead.")
    points = np.asarray(observations)
    if min(np.count_nonzero(points[:, 2] >= 0), np.count_nonzero(points[:, 2] <= 0)) < 5:
        raise ValueError("Cannot confirm both boundaries of this lane.")
    return points.T, float(np.median(pairs)) if pairs else LANE_WIDTH_M


def fit_lane(bev):
    (s, x, side), width = _track(bev)
    if not 0.78 * LANE_WIDTH_M < width < 1.25 * LANE_WIDTH_M:
        raise ValueError("Lane width outside camera calibration.")

    # Robust polynomial in forward meters. Penalize an unsupported change
    # in curvature, particularly when only two dashes are visible.
    z = (s - 15.0) / 15.0
    design = np.column_stack([np.ones_like(z), z, z*z, z*z*z])
    base = np.where(side == 0, 1.0, 0.25)
    weights = base.copy()
    regularizer = np.diag([0.0, 0.0, 0.002, 0.12])
    for _ in range(4):
        system = design.T * weights
        coeff = np.linalg.solve(system @ design + regularizer, system @ x)
        residual = abs(x - design @ coeff)
        weights = base / np.maximum(1.0, residual / 0.12)
    error = float(np.sqrt(np.average(residual**2, weights=weights)))
    if error > 0.32:
        raise ValueError("Inconsistent lane markings.")

    forward = (START_POINT[1] - np.arange(bev.shape[0])) * MPP
    center = START_POINT[0] + np.polynomial.polynomial.polyval(
        (forward - 15.0) / 15.0, coeff) / MPP
    # On a curve a horizontal slice through the lane is wider.
    half = (width / (2 * MPP)) * np.hypot(1.0, np.gradient(center))
    if abs(center[START_POINT[1]] - START_POINT[0]) > half[START_POINT[1]]:
        raise ValueError("Car outside the identified lane.")
    # Do not follow the fitted curve past the last stripe or out of view.
    y0 = START_POINT[1] - round(min(PLAN_HORIZON_M, s[-1]) / MPP)
    invalid = np.flatnonzero((center < 5) | (center > bev.shape[1] - 6))
    invalid = invalid[(invalid >= y0) & (invalid <= START_POINT[1])]
    if invalid.size:
        y0 = int(invalid[-1] + 1)
    if (START_POINT[1] - y0) * MPP < 10.0:
        raise ValueError("Lane leaves the view too soon.")
    return Lane(center, half, y0, width, error)


def find_end_point(bev):
    """Return the center of the last reliable row of the raw warped mask."""
    return fit_lane(bev).endpoint
