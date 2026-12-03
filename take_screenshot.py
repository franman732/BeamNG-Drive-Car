import pyautogui
import cv2
import time
import numpy as np
import math

THRESHOLD = 175
BOTTOMPERC = .7910 # This is what in the image is bottom. Keep in mind, lower is higher pixel value.
TOPPERC = .4979 # This is what in the image is top
TOPLEFTRECT = (.4160, .5257)
BOTTOMRIGHTRECT = (.5890, .9167)

LowerY = .7396
leftUpperX = .4137
UpperY = .3667
rightUpperX = .5941 

counter = 0

while True:
    time.sleep(1.5)

    pil_image = pyautogui.screenshot()
    numpyImage = np.array(pil_image)
    gaussianBlurred = cv2.GaussianBlur(numpyImage, (3,3), 3)
    opencvImage = cv2.cvtColor(gaussianBlurred, cv2.COLOR_RGB2GRAY)
    HSV = cv2.cvtColor(gaussianBlurred, cv2.COLOR_RGB2HSV)

    gray = cv2.cvtColor(numpyImage, cv2.COLOR_RGB2GRAY)

    height, width = opencvImage.shape[:2]
    CartopLeft = (int(width * TOPLEFTRECT[0]), int(height * TOPLEFTRECT[1]))
    CarbotRight = (int(width * BOTTOMRIGHTRECT[0]), int(height * BOTTOMRIGHTRECT[1]))

    streetMask = np.zeros((height, width), dtype=np.uint8)
    streetVertices = np.array([ # Top left, clockwise right.
                    [int(width * leftUpperX), int(height * UpperY)],
                    [int(width * rightUpperX), int(height * UpperY)],
                    [width, int(height * LowerY)],
                    [width, height],
                    [0, height],
                    [0, int(height * LowerY)]
                    ])

    cv2.fillPoly(streetMask, [streetVertices], 255)

    print("HEIGHT: ", height, " WIDTH: ", width)

    bottom = math.ceil(BOTTOMPERC * height)
    top = math.floor(TOPPERC * height)

    print("BOTTOM:", bottom, " TOP:", top)

    mask = opencvImage > THRESHOLD
    grayMask = gray > THRESHOLD
    satMask = (HSV[:, :, 1] < 50)
    valueMask = (HSV[:, :, 2] < 50)

    h = HSV[:, :, 0]
    s = HSV[:, :, 1]
    v = HSV[:, :, 2]

    # White/gray objects that are sufficiently bright
    hsv_mask = (s < 70) & (v > 150)
    yellowMask = (20 < h) & (h < 30)

    result = (hsv_mask * 255).astype(np.uint8)
    car = (yellowMask * 255).astype(np.uint8)

    filtered = (mask * 255).astype(np.uint8)
    gray = (grayMask[top:bottom] * 255).astype(np.uint8)
    satMask = satMask.astype(np.uint8) * 255
    valMask = valueMask.astype(np.uint8) * 255

    resultMixed = np.where(result > 0, 0, satMask)
    blurredResult = cv2.GaussianBlur(resultMixed, (3,3), 3)

    kernel = np.ones((5, 5), np.uint8)
    blurredCar = cv2.GaussianBlur(car, (7,7), 5)

    binary = cv2.morphologyEx(
        blurredCar,
        cv2.MORPH_CLOSE,
        kernel
    )

    _, binary = cv2.threshold(binary, 0, 255, cv2.THRESH_BINARY)

    invertedCar = np.bitwise_not(binary.astype(np.uint8))
    cv2.rectangle(invertedCar, CartopLeft, CarbotRight, color=(0, 0, 0), thickness = -1)

    #cv2.imshow("preFinalRes: ", result)
    #cv2.imshow("preFinalFitered: ", filtered)
    #cv2.imshow("PREROAD: ", streetMask)

    finalResult = cv2.bitwise_and(invertedCar, result)
    finalResult = cv2.bitwise_and(streetMask, finalResult)

    finalFiltered = cv2.bitwise_and(filtered, invertedCar)
    finalFiltered = cv2.bitwise_and(finalFiltered, streetMask)

    finalFilteredLaneImage = np.zeros((height, width), dtype=np.uint8)
    linesFinalFiltered = cv2.HoughLinesP(
            finalFiltered,
            rho=1,
            theta=np.pi / 180,
            threshold=60,
            minLineLength=15,
            maxLineGap=80
        )
    
    for line in linesFinalFiltered:
        x1, y1, x2, y2 = line
        # Draw a green line with a thickness of 2 pixels
        cv2.line(finalFilteredLaneImage, (x1, y1), (x2, y2), color=255, thickness=2)    


    finalResultLaneImage = np.zeros((height, width), dtype=np.uint8)
    linesFinalResult = cv2.HoughLinesP(
            finalResult,
            rho=1,
            theta=np.pi / 180,
            threshold=60,
            minLineLength=15,
            maxLineGap=80
        )
    
    for line in linesFinalResult:
        x1, y1, x2, y2 = line
        # Draw a green line with a thickness of 2 pixels
        cv2.line(finalResultLaneImage, (x1, y1), (x2, y2), color=255, thickness=2)   
 
    #cv2.imshow("road: ", streetMask)
    #cv2.imshow("FINALFILTERED: ", laneImage)
    #cv2.imshow("finalResult: ", finalResult)
    #cv2.imshow("finalFiltered: ", finalFiltered)
    #cv2.waitKey(0)
    #cv2.destroyAllWindows()

    #success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG/" + str(counter) + ".png", numpyImage)

    """cv2.imshow("HSV: ", result)
    cv2.imshow("GRAY: ", filtered)
    cv2.imshow("car: ", car)
    #cv2.imshow("H: ", h)
    #cv2.imshow("RESULTING: ", result_mask)
    #cv2.imshow("FILTERED: ", filtered)
    #cv2.imshow("CLEANED: ", filtered)
    cv2.waitKey(0)
    cv2.destroyAllWindows()"""

    #success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_CAR/" + str(counter) + ".png", invertedCar)
    success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_HSV_FINAL/" + str(counter) + ".png", finalResultLaneImage)
    #success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNGresultMixed_BLURRED/" + str(counter) + ".png", blurredResult)
    success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_GRAY_FINAL/" + str(counter) + ".png", finalFilteredLaneImage)

    print("COUNT: ", counter, " FINALRESULT: ", cv2.countNonZero(finalResult), " WHITEFILTERED: ", cv2.countNonZero(finalFiltered))

    counter += 1