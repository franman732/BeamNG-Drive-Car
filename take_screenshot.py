import pyautogui
import cv2
import time
import numpy as np
import math

THRESHOLD = 175
TOPLEFTRECT = (.4160, .5257)
BOTTOMRIGHTRECT = (.5890, .9167)
WINDOWSBAR = 40
SIZEFILTERY = .4514

LowerY = .7396
leftUpperX = .4137
UpperY = .3667
rightUpperX = .5941 

MIN_SIZE_GRAY = 80
MIN_SIZE_HSV = 80

def take_screenshot():
    pil_image = pyautogui.screenshot()
    numpyImage = np.array(pil_image)[:-WINDOWSBAR, :]

    return numpyImage

def preprocess_image(image):
    gaussianBlurred = cv2.GaussianBlur(image, (3,3), 3)
    gray = cv2.cvtColor(gaussianBlurred, cv2.COLOR_RGB2GRAY)
    HSV = cv2.cvtColor(gaussianBlurred, cv2.COLOR_RGB2HSV)

    return gray, HSV

def create_masks(HSV):
    height, width = HSV.shape[0:2]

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

    h = HSV[:, :, 0]
    s = HSV[:, :, 1]

    # Remove the yellow car only around the car, and only strongly coloured
    # pixels, so warm-looking white paint and yellow road lines survive.
    yellowMask = (20 < h) & (h < 30) & (s > 100)
    nearCar = np.zeros_like(yellowMask)
    nearCar[int(height * 0.48):int(height * 0.95),
            int(width * 0.37):int(width * 0.63)] = True
    car = ((yellowMask & nearCar) * 255).astype(np.uint8)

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

    maskFinal = cv2.bitwise_and(invertedCar, streetMask)

    return maskFinal

def filter_gray(gray, streetMask):
    gray = gray > THRESHOLD   
    
    filteredGray = (gray * 255).astype(np.uint8)
    finalGray = cv2.bitwise_and(streetMask, filteredGray)

    return finalGray

def filter_HSV(HSV, streetMask):
    s = HSV[:, :, 1]
    v = HSV[:, :, 2]
    
    filteredHSV = (s < 70) & (v > 150)
    filteredHSV = (filteredHSV * 255).astype(np.uint8)

    final_HSV = cv2.bitwise_and(filteredHSV, streetMask)

    return final_HSV

def calc_Vsum(HSV, streetMask):
    v = HSV[:, :, 2]
    v = cv2.bitwise_and(v, streetMask)

    return v.astype(np.uint64).sum()

def post_process_gray(finalGray):
    height = finalGray.shape[0]
    yThreshold = math.floor(height * SIZEFILTERY)

    lowerGray = finalGray[yThreshold:, :].copy()
    lowerGray = cv2.medianBlur(lowerGray, 7)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        lowerGray,
        connectivity=8
    )

    finalLowerGray = np.zeros_like(lowerGray)
    for i in range(1, num_labels):  # Skip background (label 0)
        area = stats[i, cv2.CC_STAT_AREA]

        if area >= MIN_SIZE_GRAY:
            finalLowerGray[labels == i] = 255

    finalGray[yThreshold:, :] = finalLowerGray

    return finalGray

def post_process_HSV(final_HSV):
    height = final_HSV.shape[0]
    yThreshold = math.floor(height * SIZEFILTERY)

    lowerHSV = final_HSV[yThreshold:, :].copy()
    lowerHSV = cv2.medianBlur(lowerHSV, 7)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        lowerHSV,
        connectivity=8
    )

    finalLowerHSV = np.zeros_like(lowerHSV)
    for i in range(1, num_labels):  # Skip background (label 0)
        area = stats[i, cv2.CC_STAT_AREA]

        if area >= MIN_SIZE_HSV:
            finalLowerHSV[labels == i] = 255

    final_HSV[yThreshold:, :] = finalLowerHSV

    return final_HSV


DEBUG_CAPTURE = False


def process_image(originalImage):

    if originalImage is None:
        raise ValueError("Screenshot is empty.")

    finalImage = np.zeros_like(originalImage)

    gray, HSV = preprocess_image(originalImage)

    finalMask = create_masks(HSV)

    vSum = calc_Vsum(HSV, finalMask)

    # Yellow lines are too saturated / dim for the white-paint filters.
    h, s, v = cv2.split(HSV)
    yellowPaint = (15 < h) & (h < 35) & (s > 90) & (v > 150)
    yellowPaint = cv2.bitwise_and((yellowPaint * 255).astype(np.uint8), finalMask)

    if vSum >= 180000000:

        if DEBUG_CAPTURE:
            print("GRAY")

        filteredGray = cv2.bitwise_or(filter_gray(gray, finalMask), yellowPaint)
        finalImage = post_process_gray(filteredGray)

    else:

        if DEBUG_CAPTURE:
            print("HSV")

        filteredHSV = cv2.bitwise_or(filter_HSV(HSV, finalMask), yellowPaint)
        finalImage = post_process_HSV(filteredHSV)

    return finalImage


def capture_image():

    originalImage = take_screenshot()

    return process_image(originalImage)


        
        #success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_FINAL/" + str(counter) + ".png", finalImage)
        #success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_FINALGRAY/" + str(counter) + ".png", finalGray)
        #success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_FINALHSV/" + str(counter) + ".png", finalHSV)

        #print("VSUM: ", vSum, " COUNTER: ", counter)

        #counter += 1


    
"""if vSum < 200000000:
    final = resultTwo
else:
    final = result

success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_FINAL/" + str(counter) + ".png", final)

#success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_H/" + str(counter) + ".png", v)
#success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_S/" + str(counter) + ".png", s)

#success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_CAR/" + str(counter) + ".png", invertedCar)
#success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_HSV_FINAL/" + str(counter) + ".png", finalResultLaneImage)
#success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNGresultMixed_BLURRED/" + str(counter) + ".png", blurredResult)
#success = cv2.imwrite("C:/Users/Nathaniel/Documents/BEAMNG_GRAY_FINAL/" + str(counter) + ".png", finalFilteredLaneImage)

print("COUNT: ", counter, " S: ", sSum, " V: ", vSum)

counter += 1   

cv2.imshow("RESULT: ", resultTwo)
cv2.imshow("FINALFILTERED: ", finalResult)
cv2.waitKey(0)
cv2.destroyAllWindows()"""