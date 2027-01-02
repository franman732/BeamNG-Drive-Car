"""Metric inverse perspective mapping for a flat road and fixed chase view."""

from functools import lru_cache
import time

import cv2
import numpy as np

from constants import (AXLE_ROW, GRID_SIZE, HORIZON, LANE_SPREAD, LANE_WIDTH_M,
                       METERS_PER_PIXEL, PLAN_HORIZON_M, START_POINT, TEN_METRE_ROW)
from A_star_planning import create_path
from locate_end_point import fit_lane
from path_interpolation import interpolate

targetWidth, targetHeight = GRID_SIZE


@lru_cache(maxsize=4)
def perspective_matrix(width, height):
    # Flat plane projection: reciprocal distance below the horizon varies
    # linearly with forward distance. Use the same meter scale on both axes.
    near, far = AXLE_ROW - HORIZON, TEN_METRE_ROW - HORIZON
    if not near > far > 0:
        raise ValueError("Invalid camera calibration.")
    src, dst = [], []
    for forward in (0.0, PLAN_HORIZON_M):
        below = height / (1 / near + forward / 10 * (1 / far - 1 / near))
        for side in (-1, 1):
            src.append((width/2 + side * LANE_SPREAD * below / 2,
                        HORIZON * height + below))
            dst.append((START_POINT[0] + side * LANE_WIDTH_M / (2 * METERS_PER_PIXEL),
                        START_POINT[1] - forward / METERS_PER_PIXEL))
    return cv2.getPerspectiveTransform(np.float32(src), np.float32(dst))


def inverse_perspective_warp(image, imageWidth, imageHeight):
    matrix = perspective_matrix(imageWidth, imageHeight)
    return cv2.warpPerspective(image, matrix, GRID_SIZE, flags=cv2.INTER_NEAREST)


def lane_corridor(lane):
    # Block everything outside the chosen lane. Leave room for half the
    # car plus a small margin on either side. Taper clearance only when
    # already close to a stripe, so a smooth recovery can start there.
    sx, sy = START_POINT
    y = np.arange(targetHeight)
    s = (sy - y) * METERS_PER_PIXEL
    margin = 1.12 / METERS_PER_PIXEL
    available = lane.half_width[sy] - abs(lane.center[sy] - sx)
    clearance = np.minimum(margin, max(0, available - 3) + np.maximum(0, s) * 1.6)
    radius = lane.half_width - clearance
    delta = np.abs(np.arange(targetWidth)[None, :] - lane.center[:, None])
    blocked = (delta > radius[:, None]) | (y[:, None] < lane.end_row - 10)
    return blocked.astype(np.uint8) * 255


def create_occupancy_grid(image, imageWidth, imageHeight):
    bev = inverse_perspective_warp(image, imageWidth, imageHeight)
    return lane_corridor(fit_lane(bev))


def create_distance_grid(occupancy):
    distance = cv2.distanceTransform(cv2.bitwise_not(occupancy), cv2.DIST_L2, 3)
    return 0.25 * np.maximum(0, 1.0 - distance * METERS_PER_PIXEL / 0.7)


def lane_reference(lane, speed):
    # A cubic lateral correction starts at the car with its current
    # heading, joining the measured centerline with matching tangent.
    # This distributes a small correction over meters instead of one arc.
    sx, sy = START_POINT
    length = min(12.0 + 0.32 * speed, (sy - lane.end_row) * METERS_PER_PIXEL)
    t = np.clip((sy - np.arange(targetHeight)) * METERS_PER_PIXEL / length, 0, 1)
    offset = lane.center[sy] - sx
    slope = (lane.center[sy-1] - lane.center[sy+1]) / (2 * METERS_PER_PIXEL)
    correction = (offset * (1 + 2*t) + slope * length * t) * (1 - t)**2
    return lane.center - correction


class occupancyGrid:
    def __init__(self):
        self.occupancyGrid = self.distanceGrid = self.path = None
        self.carValues = self.endPoint = self.lane = self.captureTime = None

    def updateData(self, image, carValues=None, captureTime=None):
        if captureTime is None:
            captureTime = time.perf_counter()
        if carValues is None:
            from get_data import get_car_data
            car = get_car_data()
            if car is None:
                raise ValueError("Vehicle telemetry is unavailable.")
            carValues = (*car.carPos[:2], car.carRot[2], car.carVel)
        velocity = np.asarray(carValues[3], dtype=float).copy()
        if (velocity.ndim != 1 or len(velocity) < 2 or not np.isfinite(velocity).all()
                or not np.isfinite(carValues[:3]).all()):
            raise ValueError("Invalid capture-time telemetry.")
        if image.ndim != 2 or image.dtype != np.uint8:
            raise ValueError("Expected a single-channel byte mask.")

        bev = inverse_perspective_warp(image, image.shape[1], image.shape[0])
        lane = fit_lane(bev)
        occupancy = lane_corridor(lane)
        distance = create_distance_grid(occupancy)
        guide = lane_reference(lane, float(np.linalg.norm(velocity[:2])))
        waypoints = create_path(occupancy, START_POINT, lane.endpoint, distance,
                                reference=guide)
        if waypoints is None or len(waypoints) < 2:
            raise ValueError("Hybrid A* found no usable lane path.")
        path = interpolate(waypoints, occupancy)
        if not all(np.isfinite(a).all() for a in path):
            raise ValueError("Non-finite trajectory.")
        self.occupancyGrid, self.distanceGrid = occupancy, distance
        self.lane, self.endPoint, self.path = lane, lane.endpoint, path
        self.carValues = (*carValues[:3], velocity)
        self.captureTime = float(captureTime)
        return self
