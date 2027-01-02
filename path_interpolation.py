"""Clamped cubic spline through Hybrid A* waypoints in grid pixels."""

import numpy as np
from constants import METERS_PER_PIXEL

STEP_SIZE = 0.07                 # desired arc-length resolution, meters
MIN_WAYPOINT_DIST = 1.2 / METERS_PER_PIXEL


def _distances(points):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def _sample(points, distances, samples):
    return np.column_stack([np.interp(samples, distances, axis) for axis in points.T])


def prune_astar_waypoints(waypoints, spacing=MIN_WAYPOINT_DIST):
    # Evenly spaced knots avoid a tiny, high-curvature last segment.
    points = np.asarray(waypoints, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
            or not np.isfinite(points).all()):
        raise ValueError("Expected a finite 2D path.")
    s = _distances(points)
    if s[-1] < 1e-6:
        raise ValueError("Path has zero length.")
    count = max(2, int(np.ceil(s[-1] / spacing)) + 1)
    return _sample(points, s, np.linspace(0, s[-1], count))


def compute_segment_direction(start, end):
    delta = np.asarray(end) - np.asarray(start)
    return delta / max(1e-12, np.linalg.norm(delta))


def collision_checker(pos, image):
    x, y = np.rint(np.atleast_2d(pos)).astype(int).T
    h, w = image.shape[:2]
    if np.any((x < 0) | (x >= w) | (y < 0) | (y >= h)):
        return True
    return bool(np.any(image[y, x] != 0))


def _clamped_spline(knots, d_0, d_n):
    # Solve for knot second derivatives. Sharing both first AND second
    # derivatives prevents spurious speed limits at segment boundaries.
    s = _distances(knots)
    h = np.diff(s)
    if np.any(h < 1e-8):
        raise ValueError("Duplicate spline knot.")
    slopes = np.diff(knots, axis=0) / h[:, None]
    main = 2.0 * (np.r_[0, h] + np.r_[h, 0])
    matrix = np.diag(main) + np.diag(h, 1) + np.diag(h, -1)
    rhs = 6.0 * np.diff(np.vstack([d_0, slopes, d_n]), axis=0)
    second = np.linalg.solve(matrix, rhs)

    # Sample at <= 0.5 pixel for the collision check.
    samples = np.linspace(0.0, s[-1], max(3, int(np.ceil(2*s[-1])) + 1))
    i = np.searchsorted(s[1:], samples).clip(max=len(h)-1)
    length = h[i, None]
    b = (samples - s[i])[:, None] / length
    a = 1 - b
    m0, m1 = second[i], second[i+1]
    pos = (a * knots[i] + b * knots[i+1] +
           ((a**3 - a)*m0 + (b**3 - b)*m1) * length**2 / 6)
    vel = slopes[i] + ((1 - 3*a*a)*m0 + (3*b*b - 1)*m1) * length / 6
    acc = a*m0 + b*m1
    return pos, vel, acc


def resample_constant_arc_length(path):
    s = _distances(path[0])
    count = max(3, int(np.ceil(s[-1] * METERS_PER_PIXEL / STEP_SIZE)) + 1)
    samples = np.linspace(0, s[-1], count)
    # Keep the analytic derivatives with respect to spline parameter.
    # Geometric curvature is independent of that parameter.
    return tuple(_sample(part, s, samples) for part in path)


def interpolate(waypoints, occupancy):
    raw = np.asarray(waypoints, dtype=float)
    for factor in (1.0, 0.5, 0.25):
        knots = prune_astar_waypoints(raw, MIN_WAYPOINT_DIST * factor)
        # A three-point one-sided derivative avoids flattening the last arc.
        if len(knots) > 2:
            end = 3*knots[-1] - 4*knots[-2] + knots[-3]
            end /= max(np.linalg.norm(end), 1e-12)
        else:
            end = compute_segment_direction(*knots)
        dense = _clamped_spline(knots, (0.0, -1.0), end)
        if not collision_checker(dense[0], occupancy):
            path = resample_constant_arc_length(dense)
            if not collision_checker(path[0], occupancy):
                return path
    raise ValueError("Spline leaves the lane corridor.")
