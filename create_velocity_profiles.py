"""Spatial speed envelopes for paths expressed in occupancy-grid pixels."""

import numpy as np
from constants import MAX_LAT_ACCEL, MAX_VELOCITY, METERS_PER_PIXEL

PLAN_ACCEL = 3.0           # m/s^2
PLAN_DECEL = 4.0           # m/s^2
SMOOTHING_M = 2.0


def calculate_curvature(interpolatedPath):
    """Signed geometric curvature in inverse pixels. Convert to 1/m once."""
    _, vel, acc = (np.asarray(a, dtype=float) for a in interpolatedPath)
    numerator = vel[:, 0]*acc[:, 1] - vel[:, 1]*acc[:, 0]
    denominator = np.linalg.norm(vel, axis=1)**3
    return np.divide(numerator, denominator, out=np.zeros_like(numerator),
                     where=denominator > 1e-12)


def calculate_heading(interpolatedPath):
    vel = np.asarray(interpolatedPath[1])
    return np.arctan2(vel[:, 1], vel[:, 0]).tolist()


def build_linear_velocity_profile(interpolatedPath, curvature, startSpeed=0.0, endSpeed=0.0):
    """Curvature in 1/m, output in m/s. Start and end are upper bounds."""
    pos = np.asarray(interpolatedPath[0], dtype=float)
    k = np.asarray(curvature, dtype=float)
    ds = np.linalg.norm(np.diff(pos, axis=0), axis=1) * METERS_PER_PIXEL
    if (len(ds) == 0 or k.shape != (len(pos),) or np.any(ds <= 0)
            or not np.isfinite(k).all() or not np.isfinite(ds).all()):
        raise ValueError("Invalid curvature or path spacing.")

    # Smooth the magnitude over ~2 m on the arc-length resampled path.
    half = min(len(ds), round(0.5 * SMOOTHING_M / np.median(ds)))
    window = np.ones(2*half + 1) / (2*half + 1)
    bend = np.convolve(np.pad(abs(k), half, mode="edge"), window, mode="valid")
    v2 = np.minimum(MAX_VELOCITY**2, MAX_LAT_ACCEL / np.maximum(bend, 1e-10))
    v2[0] = min(v2[0], max(0.0, startSpeed)**2)
    v2[-1] = min(v2[-1], max(0.0, endSpeed)**2)

    # v2[j] <= v2[i] + 2*a*(s[j]-s[i]). These running minima implement
    # the forward acceleration and backward braking passes in linear time.
    s = np.r_[0.0, np.cumsum(ds)]
    up, down = 2 * PLAN_ACCEL * s, 2 * PLAN_DECEL * s
    v2 = np.minimum.accumulate(v2 - up) + up
    v2 = np.minimum.accumulate((v2 + down)[::-1])[::-1] - down
    return np.sqrt(np.clip(v2, 0.0, MAX_VELOCITY**2))
