import numpy as np
import cv2

gap = .25

def find_end_point(dilated):
    height, width = dilated.shape[:2]

    

    for i in range(height):
        left = int(width * gap)
        right = width - left - 1

        if dilated[i, left] > 100 and dilated[i, right] > 100:
            while left < right and dilated[i, left] > 100:
                left += 1

            while right > left and dilated[i, right] > 100:
                right -= 1

            if left < right and dilated[i, left - 1] > 100 and dilated[i, right + 1] > 100:
                return ((left + right) // 2, i)

    return (width // 2, 0) # Default return if we find no other valid option.