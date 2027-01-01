import numpy as np
from constants import (
    METERS_PER_PIXEL,
    MAX_STEERING_ANGLE,
    WHEELBASE,
    MAX_VELOCITY,
    MAX_LAT_ACCEL
)

# Gentler than the car's physical limits, so throttle and brake are not slammed.
PLAN_ACCEL = 3.0    # [m/s^2]
PLAN_DECEL = 4.0    # [m/s^2]
SMOOTHING_SAMPLES = 29   # about 2 m of path


def calculate_curvature(interpolatedPath):
    pos, vel, acc = interpolatedPath

    pos = np.asarray(pos, dtype=float)
    vel = np.asarray(vel, dtype=float)
    acc = np.asarray(acc, dtype=float)

    numerator = vel[:, 0] * acc[:, 1] - vel[:, 1] * acc[:, 0]

    denominator = (vel[:, 0] ** 2 + vel[:, 1] ** 2) ** 1.5

    curvature = np.zeros(len(pos), dtype=float)

    valid = denominator > 1e-12
    curvature[valid] = numerator[valid] / denominator[valid]

    return curvature

def calculate_heading(interpolatedPath):
    pos, vel, acc = interpolatedPath

    headings = []

    for derivative in vel:
        heading = np.arctan2(derivative[1], derivative[0])
        headings.append(heading)

    return headings

def build_linear_velocity_profile(interpolatedPath, curvature, startSpeed=0.0, endSpeed=0.0):
    pos, vel, acc = interpolatedPath

    pos = np.asarray(pos, dtype=float)
    curvature = np.asarray(curvature, dtype=float)

    # Calculate distance between consecutive points in meters
    distances = np.linalg.norm(np.diff(pos, axis=0), axis=1) * METERS_PER_PIXEL

    # Calculate maximum velocity allowed by curvature
    # One full-lock step in the A* path is not a hairpin, so average first.
    smoothed = np.convolve(
        np.pad(np.abs(curvature), SMOOTHING_SAMPLES // 2, mode="edge"),
        np.ones(SMOOTHING_SAMPLES) / SMOOTHING_SAMPLES,
        mode="valid"
    )
    curvatureVelocity = np.sqrt(
        MAX_LAT_ACCEL / np.maximum(smoothed, 1e-9)
    )

    # Calculate maximum velocity allowed by steering angle
    maxCurvature = np.tan(MAX_STEERING_ANGLE) / WHEELBASE

    # Do not zero the speed here: numerical noise on a full-lock arc would cause
    # full braking. The lateral-acceleration limit above already slows the car.

    # Apply maximum straight-line velocity
    velocityProfile = np.minimum(curvatureVelocity, MAX_VELOCITY)

    # Apply starting and ending velocity constraints
    velocityProfile[0] = min(velocityProfile[0], startSpeed)
    velocityProfile[-1] = min(velocityProfile[-1], endSpeed)

    # Forward pass: limit acceleration
    for i in range(1, len(velocityProfile)):
        maxVelocity = np.sqrt(
            velocityProfile[i - 1] ** 2
            + 2 * PLAN_ACCEL * distances[i - 1]
        )

        velocityProfile[i] = min(velocityProfile[i], maxVelocity)

    # Backward pass: limit braking
    for i in range(len(velocityProfile) - 2, -1, -1):
        maxVelocity = np.sqrt(
            velocityProfile[i + 1] ** 2
            + 2 * PLAN_DECEL * distances[i]
        )

        velocityProfile[i] = min(velocityProfile[i], maxVelocity)

    # Identify path sections that exceed the steering limit.
    invalidCurvature = (
        np.abs(curvature) > maxCurvature
    )

    invalidIndices = np.flatnonzero(invalidCurvature)

    zeroVelocityIndices = np.flatnonzero(
        velocityProfile < 0.05
    )

    print("\nVELOCITY PROFILE DIAGNOSTICS")

    print("Invalid curvature count:", len(invalidIndices))
    print("Invalid curvature indices:", invalidIndices[:30])

    print("Near-zero velocity indices:", zeroVelocityIndices[:30])

    if len(invalidIndices) > 0:

        print("Invalid curvature locations:")

        for i in invalidIndices[:15]:

            print(
                f"Index: {i} | "
                f"Distance: {distances[:i].sum():.2f} m | "
                f"Curvature: {curvature[i]:.4f} | "
                f"Velocity: {velocityProfile[i]:.4f}"
            )

    return velocityProfile