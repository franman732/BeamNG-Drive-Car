METERS_PER_PIXEL = 0.05

#Car Constants
MAX_STEERING_ANGLE = 0.5688      # [rad] Max front-wheel steering angle (~24 deg) This is also hardcoded
MAX_LONG_ACCEL = 1.5           # [m/s^2] Max forward acceleration
MAX_LONG_DECEL = 2.0           # [m/s^2] Max braking deceleration
WHEELBASE = 2.65               # [m] Distance between front and rear axles (L) This is hardcoded for the Civetta Scintilla GTs Spyder
MAX_VELOCITY = 5.0             # [m/s] Top straight-line speed
MAX_LAT_ACCEL = 2.0            # [m/s^2] Max lateral acceleration before tire slip

# Starting pixel
START_POINT = (255, 772)