"""BeamNG lane assist. Distances in meters, speeds in m/s, angles in radians."""

METERS_PER_PIXEL = 0.05
GRID_SIZE = (500, 800)                 # width, height
START_POINT = (250, 772)              # rear axle on the camera centerline

MAX_STEERING_ANGLE = 0.5688           # about 32.6 degrees at full input
WHEELBASE = 2.65
MAX_LONG_ACCEL = 10.0
MAX_LONG_DECEL = 13.0
MAX_VELOCITY = 35.76                   # 72 km/h
MAX_LAT_ACCEL = 2.0                   # desired lateral acceleration in turns
STEERING_SIGN = -1.0                  # positive wheel angle = left, CMD1 left = negative
STEERING_GAIN = 1.0                   # 1.0 assumes linear input up to full lock

# Flat-road camera calibration for the supplied windowed 16:9 chase view.
# Normalized to the full desktop, including the taskbar. The dashed lines
# converge near y=381 at 2048x1152. Their separation is ~2*(y-381) pixels.
HORIZON = 381.0 / 1152.0
LANE_WIDTH_M = 5.0                    # estimated marking center to marking center
LANE_SPREAD = 2.0                     # image lane width / pixels below horizon
# At the reference rear axle and 10 m ahead, respectively. Adjust these if
# the camera zoom, height or pitch changes. A still only estimates depth.
AXLE_ROW = 1065.0 / 1152.0
TEN_METRE_ROW = 582.0 / 1152.0
PLAN_HORIZON_M = 34.0
MAX_PATH_AGE = 0.45                   # from capture, including processing time
MAX_TELEMETRY_AGE = 0.25
SAVE_SCREENSHOTS = False              # optional troubleshooting, costs frame time
LOG_DRIVE = True                      # debug/drive_log.csv
