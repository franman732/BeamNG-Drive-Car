from take_screenshot import capture_image
from get_data import BeamNGData
from create_homo_matrix import Matrixes
from pprint import pprint
from newIPW import clear_point, occupancyGrid
from locate_end_point import find_end_point
from A_star_planning import create_path
from path_interpolation import interpolate
from create_velocity_profiles import calculate_curvature, calculate_heading, build_linear_velocity_profile

import numpy as np
import cv2
import time

DESIREDWIDTH = 1280
DESIREDHEIGHT = 960
DESIREDRESOLUTION = 0.05 # in pixels / meter
START_POINT = (255, 772) # x, y determined using the center of the car on the bev image

def main():
    time.sleep(1.5)
    occupancy = occupancyGrid()

    while True:
        time.sleep(0.5)
        
        image = capture_image()
        occupancy.updateData(image)

        endPoint = find_end_point(occupancy.occupancyGrid)
        
        occupancy.occupancyGrid = cv2.cvtColor(occupancy.occupancyGrid, cv2.COLOR_GRAY2BGR)
        occupancy.clearPoint(START_POINT, 5)
        occupancy.clearPoint(endPoint, 5)
        
        occupancy.occupancyGrid[endPoint[1], endPoint[0]] = (0, 0, 255)
        occupancy.occupancyGrid[START_POINT[1], START_POINT[0]] = (0, 0, 255)

        cleaned = create_path(occupancy.occupancyGrid, START_POINT, endPoint, occupancy.distanceGrid)
        finalPath = interpolate(cleaned, occupancy.occupancyGrid)

        curvature = calculate_curvature(finalPath) / DESIREDRESOLUTION
        headings = calculate_heading(finalPath)

        linearVelocityProfile = build_linear_velocity_profile(finalPath, curvature, headings)
        

        cv2.imshow("TEST: ", occupancy.occupancyGrid)
        cv2.imshow("PREVIOUS: ", image)
        cv2.waitKey(0)



        """success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_WARPED/" + str(counter) + ".png", new)
        success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_GRAY/" + str(counter) + ".png", image)
        print("SAVED")
        counter += 1"""

        time.sleep(1.5)

main()