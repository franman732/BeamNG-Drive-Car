import numpy as np
import cv2

IMAGE_START_CORNERS = np.array([ # actual pixel values are found by multiplying by width and height to corresponding terms.
                        (0, 1),
                        (.30685, .3667),
                        (.69705, .3667),
                        (1, 1)
                        ], dtype=np.float32)

GRID_OUTPUT_CORNERS = np.array([
                        (0, 1),
                        (0, .3667),
                        (1, .3667),
                        (1, 1)
                        ], dtype=np.float32)

def inverse_perspective_warp(image, imageWidth, imageHeight):
    targetWidth = imageWidth
    targetHeight = imageHeight - GRID_OUTPUT_CORNERS[1][1] * imageHeight

    src_pts = IMAGE_START_CORNERS * np.array([imageWidth, imageHeight], dtype=np.float32)
    dst_pts = GRID_OUTPUT_CORNERS * np.array([targetWidth, targetHeight], dtype=np.float32)

    projectMatrix = cv2.getPerspectiveTransform(src_pts, dst_pts)

    warped = cv2.warpPerspective(image, projectMatrix, (int(targetWidth), int(targetHeight)), flags=cv2.INTER_NEAREST)


    return warped

    """cv2.imshow("Bird's-Eye View", warped)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    raw_visibility = np.full((targetHeight, targetWidth), 255, dtype=np.uint8)
    bev_visibility = cv2.warpPerspective(raw_visibility, projectMatrix, (targetWidth, targetHeight), flags=cv2.INTER_NEAREST)"""
