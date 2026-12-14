from take_screenshot import capture_image
from get_data import BeamNGData
from create_homo_matrix import homologousMatrix
from pprint import pprint
import cv2
import time

DESIREDWIDTH = 1280
DESIREDHEIGHT = 960
DESIREDRESOLUTION = 20 # in pixels / meter

def main():
    time.sleep(1.5)
    
    data = BeamNGData()
    while True:
        data.getData()
        image = capture_image()

        height, width = image.shape[:2]

        h = homologousMatrix(DESIREDRESOLUTION, DESIREDWIDTH, DESIREDHEIGHT)
        pprint(vars(data))
        
        homo = h.create_homo_matrix(data, width, height)

        bev = cv2.warpPerspective(
            image,
            homo,
            (DESIREDWIDTH, DESIREDHEIGHT)
        )

        print("HOMO: ", homo)


        cv2.imshow("Original", image)
        cv2.imshow("Bird's Eye View", bev)
        cv2.waitKey(0)


        time.sleep(1.5)

main()