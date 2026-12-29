from take_screenshot import capture_image
from get_data import BeamNGData
from create_homo_matrix import Matrixes
from pprint import pprint
from newIPW import create_occupancy_grid, create_distance_grid, clear_point
from locate_end_point import find_end_point
from A_star_planning import create_path
from path_interpolation import interpolate

import numpy as np
import cv2
import time

DESIREDWIDTH = 1280
DESIREDHEIGHT = 960
DESIREDRESOLUTION = 20 # in pixels / meter

START_POINT = (255, 772) # x, y determined using the center of the car on the bev image

def main():
    time.sleep(1.5)
    #data = BeamNGData()
    counter = 0

    while True:
        #data.getData()

        #pprint(vars(data))
        time.sleep(0.5)
        
        image = capture_image()
        height, width = image.shape[:2]

        dilated = create_occupancy_grid(image, width, height)
        distanceScored = create_distance_grid(dilated)

        endPoint = find_end_point(dilated)
        
        converted = cv2.cvtColor(dilated, cv2.COLOR_GRAY2BGR)
        clear_point(converted, START_POINT, 5)
        clear_point(converted, endPoint, 5)
        
        converted[endPoint[1], endPoint[0]] = (0, 0, 255)
        converted[START_POINT[1], START_POINT[0]] = (0, 0, 255)

        cleaned = create_path(converted, START_POINT, endPoint, distanceScored)
        finalPath = interpolate(cleaned, converted)

        cv2.imshow("TEST: ", converted)
        cv2.imshow("PREVIOUS: ", image)
        cv2.waitKey(0)



        """success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_WARPED/" + str(counter) + ".png", new)
        success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_GRAY/" + str(counter) + ".png", image)
        print("SAVED")
        counter += 1"""

        time.sleep(1.5)

main()