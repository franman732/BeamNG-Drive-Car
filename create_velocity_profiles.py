import numpy as np
from main import DESIREDRESOLUTION

LOOKAHEAD_DIST = 0.49          # [m] Lookahead distance for Pure Pursuit / velocity planning
WHEELBASE = 2.65               # [m] Distance between front and rear axles (L) This is hardcoded for the Civetta Scintilla GTs Spyder
MAX_STEERING_ANGLE = 0.5688      # [rad] Max front-wheel steering angle (~24 deg) This is also hardcoded
MAX_VELOCITY = 5.0             # [m/s] Top straight-line speed
MAX_LAT_ACCEL = 2.0            # [m/s^2] Max lateral acceleration before tire slip
MAX_LONG_ACCEL = 1.5           # [m/s^2] Max forward acceleration
MAX_LONG_DECEL = 2.0           # [m/s^2] Max braking deceleration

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

def wrap_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi

def world_to_grid_pose(
    worldPos: np.ndarray,
    worldDir: np.ndarray,
    captureWorldPos: np.ndarray,
    captureWorldDir: np.ndarray,
    startPos: np.ndarray,
    metersPerPixel: float
) -> np.ndarray:

    worldPos = np.asarray(worldPos, dtype=float)[:2]
    captureWorldPos = np.asarray(captureWorldPos, dtype=float)[:2]

    worldDir = np.asarray(worldDir, dtype=float)[:2]
    captureWorldDir = np.asarray(captureWorldDir, dtype=float)[:2]

    startPos = np.asarray(startPos, dtype=float)

    if metersPerPixel <= 0:
        raise ValueError("metersPerPixel must be positive.")

    # Normalize forward direction vectors
    worldDir /= np.linalg.norm(worldDir)
    captureWorldDir /= np.linalg.norm(captureWorldDir)

    # Calculate world displacement
    delta = worldPos - captureWorldPos

    # Determine grid directions using the captured forward vector
    gridUp = captureWorldDir
    gridRight = np.array([gridUp[1], -gridUp[0]])

    # Project world displacement into grid coordinates
    gridX = np.dot(delta, gridRight)
    gridY = np.dot(delta, gridUp)

    # Convert meters into occupancy-grid pixels
    pixelX = startPos[0] + gridX / metersPerPixel
    pixelY = startPos[1] - gridY / metersPerPixel

    # Calculate relative heading change
    cross = (
        captureWorldDir[0] * worldDir[1]
        - captureWorldDir[1] * worldDir[0]
    )

    dot = np.dot(captureWorldDir, worldDir)

    deltaAngle = np.arctan2(cross, dot)

    return np.array([
        pixelX,
        pixelY,
        wrap_angle(deltaAngle)
    ])

def find_closest_point(interpolatedPoints, desiredHeadings, currentPos):
    
    interpolatedPoints = np.column_stack((interpolatedPoints, desiredHeadings))
    currentPos = np.asarray(currentPos, dtype=float)

    if len(interpolatedPoints) == 0:
        raise ValueError("Interpolated path cannot be empty.")

    distances = np.linalg.norm(
        interpolatedPoints - currentPos,
        axis=1
    )

    closestIndex = np.argmin(distances)

    return (
        closestIndex,
        interpolatedPoints[closestIndex],
        distances[closestIndex]
    )

def build_linear_velocity_profile(interpolatedPath, curvature, startSpeed=0.0, endSpeed=0.0):
    pos, vel, acc = interpolatedPath

    pos = np.asarray(pos, dtype=float)
    curvature = np.asarray(curvature, dtype=float)

    # Calculate distance between consecutive points in meters
    distances = np.linalg.norm(np.diff(pos, axis=0), axis=1) * DESIREDRESOLUTION

    # Calculate maximum velocity allowed by curvature
    curvatureVelocity = np.sqrt(
        MAX_LAT_ACCEL / np.maximum(np.abs(curvature), 1e-9)
    )

    # Calculate maximum velocity allowed by steering angle
    maxCurvature = np.tan(MAX_STEERING_ANGLE) / WHEELBASE

    curvatureVelocity[np.abs(curvature) > maxCurvature] = 0.0

    # Apply maximum straight-line velocity
    velocityProfile = np.minimum(curvatureVelocity, MAX_VELOCITY)

    # Apply starting and ending velocity constraints
    velocityProfile[0] = min(velocityProfile[0], startSpeed)
    velocityProfile[-1] = min(velocityProfile[-1], endSpeed)

    # Forward pass: limit acceleration
    for i in range(1, len(velocityProfile)):
        maxVelocity = np.sqrt(
            velocityProfile[i - 1] ** 2
            + 2 * MAX_LONG_ACCEL * distances[i - 1]
        )

        velocityProfile[i] = min(velocityProfile[i], maxVelocity)

    # Backward pass: limit braking
    for i in range(len(velocityProfile) - 2, -1, -1):
        maxVelocity = np.sqrt(
            velocityProfile[i + 1] ** 2
            + 2 * MAX_LONG_DECEL * distances[i]
        )

        velocityProfile[i] = min(velocityProfile[i], maxVelocity)

    return velocityProfile