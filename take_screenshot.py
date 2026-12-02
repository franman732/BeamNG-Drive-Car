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
    topLeft = (int(width * TOPLEFTRECT[0]), int(height * TOPLEFTRECT[1]))
    botRight = (int(width * BOTTOMRIGHTRECT[0]), int(height * BOTTOMRIGHTRECT[1]))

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

    #cv2.imshow("carr: ", car)
    #cv2.imshow("FILTELRSKH: ", filtered)

    binary = cv2.morphologyEx(
        blurredCar,
        cv2.MORPH_CLOSE,
        kernel
    )

    #cv2.imshow("bin: ", binary)

    _, binary = cv2.threshold(binary, 0, 255, cv2.THRESH_BINARY)

    #cv2.imshow("FULL BIN: ", binary)

    """_, thresh = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)

    contours, hierarchy = cv2.findContours(
    thresh,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
    )

    car_contour = max(contours, key=cv2.contourArea)

    perimeter = cv2.arcLength(car_contour, True)

    epsilon = 0.005 * perimeter

    polygon = cv2.approxPolyDP(
        car_contour,
        epsilon,
        True
    )"""

    invertedCar = np.bitwise_not(binary.astype(np.uint8))
    cv2.rectangle(invertedCar, topLeft, botRight, color=(0, 0, 0), thickness = -1)

    #cv2.imshow("INVERT: ", invertedCar)
    #cv2.imshow("RESULT: ", result)

    finalResult = cv2.bitwise_and(invertedCar, result)
    finalFiltered = cv2.bitwise_and(filtered, invertedCar)
 
    ##cv2.imshow("final: ", finalFiltered)
    #cv2.imshow("OTHERS: ", finalResult)
    #cv2.waitKey(0)
    #cv2.destroyAllWindows()

    """cv2.imshow("HSV: ", result)
    cv2.imshow("GRAY: ", filtered)
    cv2.imshow("car: ", car)
    #cv2.imshow("H: ", h)
    #cv2.imshow("RESULTING: ", result_mask)
    #cv2.imshow("FILTERED: ", filtered)
    #cv2.imshow("CLEANED: ", filtered)
    cv2.waitKey(0)
    cv2.destroyAllWindows()"""

    success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_CAR/" + str(counter) + ".png", invertedCar)
    success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_HSV_FINAL/" + str(counter) + ".png", finalResult)
    #success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNGresultMixed_BLURRED/" + str(counter) + ".png", blurredResult)
    success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_GRAY_FINAL/" + str(counter) + ".png", finalFiltered)

    print("COUNT: ", counter, " FINALRESULT: ", cv2.countNonZero(finalResult), " WHITEFILTERED: ", cv2.countNonZero(finalFiltered))

    counter += 1