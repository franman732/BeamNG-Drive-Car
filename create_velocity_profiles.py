import numpy as np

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