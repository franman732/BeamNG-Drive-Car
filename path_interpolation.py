import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Callable, Optional

STEP_SIZE = 0.07               # [m] Constant spatial distance between trajectory points
MIN_WAYPOINT_DIST = 0.15       # [m] Minimum spacing when pruning raw A* grid points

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

    # Chord-length parameterization h = ||p1 - p0||
    h = float(np.linalg.norm(p1 - p0))
    if h < 1e-9:
        t = np.zeros(1)
        return t, p0[None, :], d0[None, :], np.zeros((1, 2))

    # Scale unit direction vectors by chord length h so parameterization stays well-behaved
    v0 = h * (d0 / (np.linalg.norm(d0) + 1e-9))
    v1 = h * (d1 / (np.linalg.norm(d1) + 1e-9))

    # Closed-form clamped cubic polynomial coefficients for S(t) = a + b*t + c*t^2 + d*t^3
    # Satisfies: S(0)=p0, S(h)=p1, S'(0)=v0, S'(h)=v1
    a = p0
    b = v0
    c = (3.0 * (p1 - p0) / (h ** 2)) - ((2.0 * v0 + v1) / h)
    d = (-2.0 * (p1 - p0) / (h ** 3)) + ((v0 + v1) / (h ** 2))

    t = np.linspace(0.0, h, num_samples)
    t_col = t[:, None]  # Shape (N, 1) for vectorized 2D evaluation

    pos = a + b * t_col + c * (t_col ** 2) + d * (t_col ** 3)
    vel = b + 2.0 * c * t_col + 3.0 * d * (t_col ** 2)
    acc = 2.0 * c + 6.0 * d * t_col

    return t, pos, vel, acc

def prune_astar_waypoints(
    waypoints: List[Tuple[float, float]],
    min_dist: float = MIN_WAYPOINT_DIST
) -> np.ndarray:
    """Removes collinear staircase points and overly dense points from raw A* output."""
    pts = np.asarray(waypoints, dtype=float)
    if len(pts) <= 2:
        return pts

    spaced = [waypoints[0]]
    for i in range(1, len(waypoints) - 1):
        if np.linalg.norm(waypoints[i] - spaced[-1]) >= min_dist:
            spaced.append(waypoints[i])
    if np.linalg.norm(waypoints[-1] - spaced[-1]) < 1e-6 and len(spaced) > 1:
        spaced[-1] = waypoints[-1]
    else:
        spaced.append(waypoints[-1])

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
    d_0: Tuple[float, float],  # Desired starting heading / current heading / 0 most likely
    d_n: Tuple[float, float]   # Desired ending heading.
) -> np.ndarray:
    """
    Computes continuous tangent directions at every interior waypoint using Catmull-Rom /
    chord-weighted finite differences, while clamping the first and last derivatives to d_0 and d_n.
    """
    n = len(waypoints)
    tangents = np.zeros_like(waypoints, dtype=float)
    tangents[0] = np.asarray(d_0, dtype=float)
    tangents[-1] = np.asarray(d_n, dtype=float)

    for i in range(1, n - 1):
        dir_prev = compute_segment_direction(waypoints[i - 1], waypoints[i])
        dir_next = compute_segment_direction(waypoints[i], waypoints[i + 1])
        tangents[i] = dir_prev + dir_next

    return tangents

def collision_checker(pos, image):
    x = int(pos[0])
    y = int(pos[1])

    if image[y, x] != 0:
        return True

    return False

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
def resample_constant_arc_length(
    derivatives: Tuple[np.ndarray, np.ndarray, np.ndarray],
    step_size: float = STEP_SIZE
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resamples dense spline arrays so every consecutive point is spaced by `step_size`."""
    pos, vel, acc = derivatives
    
    diffs = np.diff(pos, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total_length = cum_s[-1]

    if total_length < step_size:
        return pos, vel, acc

    # Target arc-length grid: 0.00, 0.07, 0.14, ..., total_length
    num_steps = int(np.floor(total_length / step_size)) + 1
    s_target = np.linspace(0.0, (num_steps - 1) * step_size, num_steps)

    # Interpolate position, 1st derivative, and 2nd derivative along arc length s
    pos_resampled = np.column_stack([
        np.interp(s_target, cum_s, pos[:, 0]),
        np.interp(s_target, cum_s, pos[:, 1]),
    ])
    vel_resampled = np.column_stack([
        np.interp(s_target, cum_s, vel[:, 0]),
        np.interp(s_target, cum_s, vel[:, 1]),
    ])
    acc_resampled = np.column_stack([
        np.interp(s_target, cum_s, acc[:, 0]),
        np.interp(s_target, cum_s, acc[:, 1]),
    ])

    return pos_resampled, vel_resampled, acc_resampled

def interpolate(waypoints, occupancy):
    endPoint = np.asarray(waypoints[-1])
    endingTangent = compute_segment_direction(np.asarray(waypoints[-1]), np.asarray(endPoint))
    startingTangent = (0, -1)

    pruned_A_Star = prune_astar_waypoints(waypoints)
    unstandardizedPath = build_collision_free_spline(pruned_A_Star, startingTangent, endingTangent, occupancy)
    finalPath = resample_constant_arc_length(unstandardizedPath)

    return finalPath