from get_data import beamng_data
from drive_controller import DriveController
from photo_controller import PhotoController

import time

# Initialize controllers
driveController = DriveController(
    updateRate=60
)

photoController = PhotoController(
    driveController,
    updateRate=30
)

# Start controllers
driveController.start()
photoController.start()

try:
    while True:
        time.sleep(1)

except KeyboardInterrupt:
    print("Shutting down controllers...")

    photoController.stop()
    driveController.stop()
    beamng_data.stop()


# extensions.load('auto_receiver')



"""from take_screenshot import capture_image
from get_data import BeamNGData
from create_homo_matrix import Matrixes
from pprint import pprint
from newIPW import clear_point, occupancyGrid
from locate_end_point import find_end_point

import numpy as np
import cv2
import time

DESIREDWIDTH = 1280
DESIREDHEIGHT = 960
START_POINT = (255, 772) # x, y determined using the center of the car on the bev image

def main():
    time.sleep(1.5)
    occupancy = occupancyGrid()

    while True:
        time.sleep(0.5)
        
        image = capture_image()
        occupancy.updateData(image)
        
        occupancy.occupancyGrid = cv2.cvtColor(occupancy.occupancyGrid, cv2.COLOR_GRAY2BGR)
        
        occupancy.occupancyGrid[occupancy.endPoint[1], occupancy.endPoint[0]] = (0, 0, 255)
        occupancy.occupancyGrid[START_POINT[1], START_POINT[0]] = (0, 0, 255)

        cv2.imshow("TEST: ", occupancy.occupancyGrid)
        cv2.imshow("PREVIOUS: ", image)
        cv2.waitKey(0)



        success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_ERRORS/" + str(counter) + ".png", new)
        success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_GRAY/" + str(counter) + ".png", image)
        print("SAVED")
        counter += 1

        time.sleep(1.5) 

main()"""