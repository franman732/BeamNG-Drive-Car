import numpy as np
import cv2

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

def create_distance_grid(dilated):
    dist = cv2.distanceTransform(dilated, cv2.DIST_L2, distanceKernel)

    return dist