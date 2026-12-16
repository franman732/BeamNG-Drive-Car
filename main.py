from take_screenshot import capture_image
from get_data import BeamNGData
from create_homo_matrix import Matrixes
from pprint import pprint
from newIPW import create_occupancy_grid

import numpy as np
import cv2
import time

DESIREDWIDTH = 1280
DESIREDHEIGHT = 960
DESIREDRESOLUTION = 20 # in pixels / meter

def main():
    time.sleep(1.5)
    
    #data = BeamNGData()
    #h = Matrixes(DESIREDRESOLUTION, DESIREDWIDTH, DESIREDHEIGHT, -0.22, 0)

    counter = 0

    while True:
        #data.getData()

        #pprint(vars(data))
        time.sleep(0.5)
        
        """if (data.carPos is None or
            data.camWorldPos is None or
            data.Q is None or
            data.G is None
        ):
            time.sleep(0.01)
            print("SKIPPING")
            continue"""
        
        image = capture_image()

        height, width = image.shape[:2]

        new = create_occupancy_grid(image, width, height)

        success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_WARPED/" + str(counter) + ".png", new)
        success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_GRAY/" + str(counter) + ".png", image)
        print("SAVED")
        counter += 1

        time.sleep(1.5)

main()