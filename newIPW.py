import numpy as np
import cv2
from dataclasses import dataclass
from get_data import get_car_data
from main import START_POINT
from locate_end_point import find_end_point
from path_interpolation import interpolate
from A_star_planning import create_path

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

dilationKernel = np.ones((185, 185), np.uint8)
morphologyKernel = np.ones((65, 65), np.uint8)
distanceKernel = 5

class occupancyGrid():
    def __init__(self):
        self.occupancyGrid = None
        self.distanceGrid = None
        self.path = None
        self.carValues = (0, 0, 0, None) # World pos, then angle (x, y, theta). The angle measured is yaw
        self.endPoint = None

    def updateData(self, image):
        height, width = image.shape
        
        carVals = get_car_data()
        self.carValues = (carVals.carPos[0], carVals.carPos[1], carVals.carRot[2], carVals.carVel)
        self.occupancyGrid = create_occupancy_grid(image, width, height)
        self.distanceGrid = create_distance_grid(self.occupancyGrid) 
        self.endPoint = find_end_point(self.occupancyGrid)
        waypoints = create_path(self.occupancyGrid, START_POINT, self.endPoint, self.distanceGrid)
        self.path = interpolate(waypoints, self.occupancyGrid)

        clear_point(self.occupancyGrid, START_POINT, 5)
        clear_point(self.occupancyGrid, self.endPoint, 5)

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