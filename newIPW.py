import numpy as np
import cv2
from get_data import get_car_data
from constants import START_POINT
from locate_end_point import find_end_point
from path_interpolation import interpolate
from A_star_planning import (
    create_path,
    print_hybrid_astar_timings
)

IMAGE_START_CORNERS = np.array([ # actual pixel values are found by multiplying by width and height to corresponding terms.
                        (0, 1),
                        (.4760, .3667),
                        (.5240, .3667),
                        (1, 1)
                        ], dtype=np.float32)

targetWidth = 500
targetHeight = 800

GRID_OUTPUT_CORNERS = np.array([
    (100, targetHeight),  # Bottom-Left (padded 100px inward so you see outer lanes too)
    (100, 0),             # Top-Left
    (400, 0),             # Top-Right
    (400, targetHeight)   # Bottom-Right
], dtype=np.float32)

dilationKernel = np.ones((46, 46), np.uint8)
morphologyKernel = np.ones((65, 65), np.uint8)
distanceKernel = 5

import time


def timed_call(name, function, *args, **kwargs):

    start = time.perf_counter()

    try:
        return function(*args, **kwargs)

    finally:
        elapsed = (time.perf_counter() - start) * 1000.0

        print(
            f"[TIMING] {name}: {elapsed:.3f} ms"
        )

def clear_point(image, point, radius):

    height, width = image.shape[:2]

    x = int(point[0])
    y = int(point[1])

    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("Point is outside the occupancy grid.")

    # Make the area around the start/end point traversable.
    cv2.circle(
        image,
        (x, y),
        int(radius),
        0,
        -1
    )


class occupancyGrid:

    def __init__(self):

        self.occupancyGrid = None
        self.distanceGrid = None
        self.path = None

        # World position, yaw, and global velocity.
        self.carValues = (0, 0, 0, None)

        self.endPoint = None

    def updateData(self, image, carValues=None):
        totalStart = time.perf_counter()
        """
        Build a complete trajectory package from a processed image.

        carValues is an optional capture-time snapshot:
            (worldX, worldY, yaw, globalVelocity)
        """

        image = np.asarray(image)

        if image.ndim != 2:
            raise ValueError(
                "Processed image must be a single-channel binary image."
            )

        height, width = image.shape

        # --------------------------------------------------
        # 1. GET CAPTURE-TIME VEHICLE DATA
        # --------------------------------------------------

        if carValues is None:

            carData = get_car_data()

            if carData is None:
                raise ValueError("Vehicle telemetry is unavailable.")

            carValues = (
                carData.carPos[0],
                carData.carPos[1],
                carData.carRot[2],
                carData.carVel
            )

        carVelocity = np.asarray(
            carValues[3],
            dtype=float
        ).copy()

        if carVelocity.ndim != 1 or len(carVelocity) < 2:
            raise ValueError("Invalid vehicle velocity data.")

        capturedCarValues = (
            float(carValues[0]),
            float(carValues[1]),
            float(carValues[2]),
            carVelocity
        )

        if not (
            np.all(np.isfinite(capturedCarValues[:3]))
            and np.all(np.isfinite(carVelocity))
        ):
            raise ValueError("Vehicle snapshot contains invalid values.")

        # --------------------------------------------------
        # 2. CREATE OCCUPANCY GRID
        # --------------------------------------------------

        occupancy = timed_call(
            "create_occupancy_grid",
            create_occupancy_grid,
            image,
            width,
            height
        )

        # --------------------------------------------------
        # 3. FIND THE ENDPOINT
        # --------------------------------------------------

        endPoint = timed_call(
            "find_end_point",
            find_end_point,
            occupancy
        )

        if endPoint is None:
            raise ValueError("Could not find an endpoint.")

        # Clear the start and endpoint areas before path planning.
        timed_call(
            "clear_start_point",
            clear_point,
            occupancy,
            START_POINT,
            5
        )

        timed_call(
            "clear_end_point",
            clear_point,
            occupancy,
            endPoint,
            5
        )

        # --------------------------------------------------
        # 4. CREATE DISTANCE GRID
        # --------------------------------------------------

        distance = timed_call(
            "create_distance_grid",
            create_distance_grid,
            occupancy
        )

        # --------------------------------------------------
        # 5. RUN A*
        # --------------------------------------------------

        waypoints = timed_call(
            "create_path",
            create_path,
            occupancy,
            START_POINT,
            endPoint,
            distance
        )

        #print("START POINT:", START_POINT)
        #print("END POINT:", endPoint)

        #print("RAW A* WAYPOINTS:")
        #print(np.asarray(waypoints))

        if waypoints is None or len(waypoints) < 2:
            success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_ERRORS/" + "A invalid path" + ".png", occupancy)
            raise ValueError("A* did not produce a valid path.")

        # --------------------------------------------------
        # 6. INTERPOLATE THE PATH
        # --------------------------------------------------
        
        finalPath = timed_call(
            "interpolate",
            interpolate,
            waypoints,
            occupancy
        )

        positions, velocities, accelerations = finalPath

        positions = np.asarray(positions, dtype=float)
        velocities = np.asarray(velocities, dtype=float)
        accelerations = np.asarray(accelerations, dtype=float)

        if (
            positions.ndim != 2
            or positions.shape[1] != 2
            or len(positions) < 3
        ):
            raise ValueError("Interpolated path is invalid.")

        if (
            velocities.shape != positions.shape
            or accelerations.shape != positions.shape
        ):
            raise ValueError("Interpolated path arrays do not match.")

        if not (
            np.all(np.isfinite(positions))
            and np.all(np.isfinite(velocities))
            and np.all(np.isfinite(accelerations))
        ):
            raise ValueError("Interpolated path contains invalid values.")

        # --------------------------------------------------
        # 7. COMMIT COMPLETE TRAJECTORY DATA
        # --------------------------------------------------

        # These attributes are assigned only after all processing
        # has succeeded, so an incomplete object is never published.

        self.occupancyGrid = occupancy
        self.distanceGrid = distance
        self.path = finalPath

        self.carValues = capturedCarValues
        self.endPoint = endPoint

        totalElapsed = (
            time.perf_counter() - totalStart
        ) * 1000.0

        print("\n========== VISION PIPELINE TIMING ==========")
        print(f"TOTAL updateData: {totalElapsed:.3f} ms")
        print(f"Maximum theoretical update rate: {1000.0 / totalElapsed:.2f} Hz")
        print("============================================\n")

        print_hybrid_astar_timings()

        return self

def inverse_perspective_warp(image, imageWidth, imageHeight):
    src_pts = IMAGE_START_CORNERS * np.array([imageWidth, imageHeight], dtype=np.float32)
    dst_pts = GRID_OUTPUT_CORNERS

    projectMatrix = cv2.getPerspectiveTransform(src_pts, dst_pts)

    warped = cv2.warpPerspective(image, projectMatrix, (int(targetWidth), int(targetHeight)), flags=cv2.INTER_NEAREST)

    return warped

def create_occupancy_grid(image, imageWidth, imageHeight):
    bev = inverse_perspective_warp(image, imageWidth, imageHeight)

    morphed = cv2.morphologyEx(bev, cv2.MORPH_CLOSE, morphologyKernel)
    dilated = cv2.dilate(morphed, dilationKernel)

    # Near the car, only the paint itself blocks. Otherwise a car close to a line
    # starts inside the inflated area and no path can be found to get away.
    nearCar = np.zeros_like(dilated)
    cv2.circle(nearCar, START_POINT, 80, 255, -1)
    dilated[nearCar > 0] = morphed[nearCar > 0]

    return dilated

def clear_point(image, point, radius): # This is simply to clear a small area around a point if it is occupied. Mainly for start and end squares.
    center = (int(point[0]), int(point[1]))
    if image[center[1], center[0]] != 0:
        cv2.circle(image, center, int(radius), 0, -1)

def create_distance_grid(dilated):
    d_max = 25
    weight = 3.5
    
    dist = cv2.distanceTransform(cv2.bitwise_not(dilated), cv2.DIST_L2, distanceKernel)

    penalty_grid = weight * np.clip(1.0 - (dist / d_max), 0, 1)

    return penalty_grid