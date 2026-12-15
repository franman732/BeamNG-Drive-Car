from take_screenshot import capture_image
from get_data import BeamNGData
from create_homo_matrix import Matrixes
from pprint import pprint
from newIPW import inverse_perspective_warp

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

        new = inverse_perspective_warp(image, width, height)

        success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_WARPED/" + str(counter) + ".png", new)
        success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_GRAY/" + str(counter) + ".png", image)
        print("SAVED")
        counter += 1

        """cv2.imshow("ORIGINAL ", image)
        cv2.imshow("NEW: ", new)
        cv2.waitKey(0)
        cv2.destroyAllWindows()"""
        
        """homo = h.create_homo_matrix(data, width, height)

        bev = cv2.warpPerspective(
            image,
            homo,
            (DESIREDWIDTH, DESIREDHEIGHT),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        gridToImage = np.linalg.inv(homo)

        print("HOMO: ", homo)

        yy, xx = np.ogrid[
            :DESIREDHEIGHT,
            :DESIREDWIDTH
        ]

        depth = (
            gridToImage[2, 0] * xx 
            + gridToImage[2, 1] * yy
            + gridToImage[2, 2]
        )

        bev[depth <= 0] = 0

        cv2.imshow("Original", image)
        cv2.imshow("Bird's Eye View", bev)
        cv2.waitKey(0)"""


        time.sleep(1.5)

main()