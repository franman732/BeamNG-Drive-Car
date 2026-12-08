from take_screenshot import capture_image
import cv2
import time

time.sleep(1.5)

image = capture_image()

cv2.imshow("Image: ", image)
cv2.waitKey(0)