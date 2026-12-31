import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Callable, Optional
from constants import METERS_PER_PIXEL 

STEP_SIZE = 0.07               # [m] Constant spatial distance between trajectory points
MIN_WAYPOINT_DIST = 0.15 / METERS_PER_PIXEL      # [m] Minimum spacing when pruning raw A* grid points


def build_two_point_spline(
    p0: np.ndarray,
    p1: np.ndarray,
    d0: np.ndarray,
    d1: np.ndarray,
    num_samples: int = 200
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    d0 = np.asarray(d0, dtype=float)
    d1 = np.asarray(d1, dtype=float)

    # Chord-length parameterization.
    h = float(np.linalg.norm(p1 - p0))

    if h < 1e-9:

        t = np.zeros(1)

        return (
            t,
            p0[None, :],
            np.zeros((1, 2)),
            np.zeros((1, 2))
        )

    # Normalize the tangent vectors.
    # Since t ranges from 0 to h, their magnitudes
    # should be 1 rather than h.

    chordDirection = (p1 - p0) / h

    norm0 = np.linalg.norm(d0)
    norm1 = np.linalg.norm(d1)

    v0 = (
        d0 / norm0
        if norm0 > 1e-9
        else chordDirection
    )

    v1 = (
        d1 / norm1
        if norm1 > 1e-9
        else chordDirection
    )

    # Cubic polynomial coefficients:
    # S(t) = a + b*t + c*t^2 + d*t^3

    a = p0
    b = v0

    c = (
        3.0 * (p1 - p0) / (h ** 2)
        - (2.0 * v0 + v1) / h
    )

    d = (
        -2.0 * (p1 - p0) / (h ** 3)
        + (v0 + v1) / (h ** 2)
    )

    # Sample the spline.
    t = np.linspace(0.0, h, num_samples)

    t_col = t[:, None]

    pos = (
        a
        + b * t_col
        + c * (t_col ** 2)
        + d * (t_col ** 3)
    )

    vel = (
        b
        + 2.0 * c * t_col
        + 3.0 * d * (t_col ** 2)
    )

    acc = (
        2.0 * c
        + 6.0 * d * t_col
    )

    return t, pos, vel, acc


def prune_astar_waypoints(waypoints):
    pts = np.asarray(waypoints, dtype=float)

    if len(pts) <= 2:
        return pts

    spaced = [pts[0]]

    for i in range(1, len(pts) - 1):
        if np.linalg.norm(pts[i] - spaced[-1]) >= MIN_WAYPOINT_DIST:
            spaced.append(pts[i])

    if np.linalg.norm(pts[-1] - spaced[-1]) > 1e-6:
        spaced.append(pts[-1])

    return np.asarray(spaced, dtype=float)

def compute_segment_direction(p_start: np.ndarray, p_end: np.ndarray) -> np.ndarray:
    """
    Helper function that takes two points and computes the normalized tangent
    direction vector pointing from `p_start` to `p_end`.
    """
    diff = np.asarray(p_end, dtype=float) - np.asarray(p_start, dtype=float)
    length = np.linalg.norm(diff) + 1e-9
    return diff / length


def compute_waypoint_tangents(
    waypoints: np.ndarray,
    d_0: Tuple[float, float],
    d_n: Tuple[float, float]
) -> np.ndarray:

    waypoints = np.asarray(
        waypoints,
        dtype=float
    )

    n = len(waypoints)

    if n < 2:
        raise ValueError("At least two waypoints are required.")

    tangents = np.zeros_like(
        waypoints,
        dtype=float
    )

    tangents[0] = np.asarray(d_0, dtype=float)
    tangents[-1] = np.asarray(d_n, dtype=float)

    for i in range(1, n - 1):

        # Calculate actual displacement vectors.
        # Unlike normalized directions, these retain
        # the relative lengths of both segments.

        incoming = (
            waypoints[i] - waypoints[i - 1]
        )

        outgoing = (
            waypoints[i + 1] - waypoints[i]
        )

        tangent = incoming + outgoing

        magnitude = np.linalg.norm(tangent)

        if magnitude < 1e-9:

            # Handle an approximately 180-degree reversal.

            tangent = outgoing
            magnitude = np.linalg.norm(tangent)

        if magnitude < 1e-9:

            raise ValueError(
                "Could not calculate waypoint tangent."
            )

        tangents[i] = tangent / magnitude

    return tangents

def collision_checker(pos, image):
    points = np.asarray(pos, dtype=float)

    singlePoint = points.ndim == 1

    if singlePoint:
        points = points.reshape(1, 2)

    height, width = image.shape[:2]

    x = np.rint(points[:, 0]).astype(int)
    y = np.rint(points[:, 1]).astype(int)

    outOfBounds = (
        (x < 0) |
        (x >= width) |
        (y < 0) |
        (y >= height)
    )

    collision = np.ones(len(points), dtype=bool)

    valid = ~outOfBounds

    collision[valid] = image[y[valid], x[valid]] != 0

    if singlePoint:
        return bool(collision[0])

    return bool(np.any(collision))

def subdivide_fn(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """
    Returns the exact midpoint between two waypoints p1 and p2 by averaging
    their x and y coordinates.
    """
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    return (p1 + p2) / 2

# ==============================================================================
# 4. COLLISION-AWARE SPLINE CHAINING (Hook for your future collision check)
# ==============================================================================
def build_collision_free_spline(
    waypoints: np.ndarray,
    d_0: Tuple[float, float], # start direction
    d_n: Tuple[float, float], # end direction
    image,
    max_depth: int = 4
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds the full spline by chaining `build_two_point_spline` across segments.
    If `collision_checker(segment_pos)` returns True, calls `subdivide_fn(p0, p1)`
    to insert an intermediate A* waypoint and recursively rebuilds the two halves.
    """
    tangents = compute_waypoint_tangents(waypoints, d_0, d_n)

    def _solve_segment(
        p0: np.ndarray, p1: np.ndarray, t0: np.ndarray, t1: np.ndarray, depth: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        _, pos, vel, acc = build_two_point_spline(p0, p1, t0, t1, num_samples=250)

        if depth < max_depth:
            if collision_checker(pos, image):
                # Default midpoint fallback if no A* local replanner is passed yet
                p_mid = subdivide_fn(p0, p1) 
                t_mid = (p1 - p0) / (np.linalg.norm(p1 - p0) + 1e-9)

                pos1, vel1, acc1 = _solve_segment(p0, p_mid, t0, t_mid, depth + 1)
                pos2, vel2, acc2 = _solve_segment(p_mid, p1, t_mid, t1, depth + 1)

                # Concatenate without duplicating the shared midpoint
                return (
                    np.vstack([pos1[:-1], pos2]),
                    np.vstack([vel1[:-1], vel2]),
                    np.vstack([acc1[:-1], acc2]),
                )
        return pos, vel, acc

    all_pos, all_vel, all_acc = [], [], []
    for i in range(len(waypoints) - 1):
        pos, vel, acc = _solve_segment(
            waypoints[i], waypoints[i + 1], tangents[i], tangents[i + 1], depth=0
        )
        if i > 0:
            # Skip duplicate boundary point between adjacent segments
            pos, vel, acc = pos[1:], vel[1:], acc[1:]
        all_pos.append(pos)
        all_vel.append(vel)
        all_acc.append(acc)

    return np.vstack(all_pos), np.vstack(all_vel), np.vstack(all_acc)


# ==============================================================================
# 5. ARC-LENGTH RESAMPLING (Constant 0.07m Steps)
# ==============================================================================
def resample_constant_arc_length(path):
    pos = np.asarray(path[0], dtype=float)

    if len(pos) < 3:
        raise ValueError("The interpolated path needs at least three points.")

    diffs = np.diff(pos, axis=0)
    segLengths = np.linalg.norm(diffs, axis=1)

    cumulativeDistances = np.concatenate((
        [0.0],
        np.cumsum(segLengths)
    ))

    totalDistance = cumulativeDistances[-1]

    if totalDistance <= 1e-6:
        raise ValueError("Interpolated path has zero length.")

    stepSizePixels = STEP_SIZE / METERS_PER_PIXEL

    sTarget = np.arange(
        0.0,
        totalDistance,
        stepSizePixels
    )

    if len(sTarget) == 0 or totalDistance - sTarget[-1] > 1e-6:
        sTarget = np.append(sTarget, totalDistance)

    posResampled = np.column_stack((
        np.interp(sTarget, cumulativeDistances, pos[:, 0]),
        np.interp(sTarget, cumulativeDistances, pos[:, 1])
    ))

    # Derivatives with respect to arc length in pixels.
    velResampled = np.gradient(
        posResampled,
        sTarget,
        axis=0,
        edge_order=2
    )

    accResampled = np.gradient(
        velResampled,
        sTarget,
        axis=0,
        edge_order=2
    )

    return posResampled, velResampled, accResampled

def interpolate(waypoints, occupancy):
    waypoints = np.asarray(waypoints, dtype=float)

    if len(waypoints) < 2:
        raise ValueError("At least two waypoints are required.")

    prunedAStar = prune_astar_waypoints(waypoints)

    startingTangent = np.array([0.0, -1.0])

    endingTangent = compute_segment_direction(
        prunedAStar[-2],
        prunedAStar[-1]
    )

    unstandardizedPath = build_collision_free_spline(
        prunedAStar,
        startingTangent,
        endingTangent,
        occupancy
    )

    finalPath = resample_constant_arc_length(unstandardizedPath)

    return finalPath