"""Capture RGB and isolate bright, narrow white markings on sunlit asphalt."""

import cv2
import numpy as np

from constants import HORIZON, LANE_SPREAD


def take_screenshot():
    # Keep full-screen coordinates. process_image masks the taskbar and HUD.
    import pyautogui
    return np.asarray(pyautogui.screenshot())


def process_image(originalImage):
    if originalImage is None or originalImage.ndim != 3 or originalImage.shape[2] < 3:
        raise ValueError("Expected an RGB screenshot.")
    h, w = originalImage.shape[:2]
    # Older saved debug shots already have the Windows taskbar removed.
    full_height = round(w * 9 / 16)
    if abs(h - full_height) > 0.06 * full_height:
        raise ValueError("Use the calibrated 16:9 BeamNG screen.")
    top, bottom = int(0.37 * full_height), min(h, int(0.945 * full_height))
    rgb = originalImage[top:bottom, :, :3]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 3), 0)
    # The offset to the asphalt on each side grows with projected lane width.
    # This rejects wide bright surfaces and avoids a resolution-dependent
    # switch between two global brightness thresholds.
    rows = np.arange(top, bottom)
    gap = np.maximum(4, np.rint(0.052 * LANE_SPREAD * (rows - HORIZON*full_height)).astype(int))
    # Process in bands of similar scale, without full-resolution remap arrays.
    mask = np.zeros((full_height, w), np.uint8)
    for group in np.array_split(np.arange(len(rows)), 32):
        y0, y1 = group[0], group[-1] + 1
        d = int(gap[(y0 + y1) // 2])
        band = gray[y0:y1]
        mid = band[:, d:-d]
        shoulders = cv2.max(band[:, :-2*d], band[:, 2*d:])
        contrast = cv2.subtract(mid, shoulders)
        # All three channels must be bright. This also rejects the yellow car.
        white = cv2.inRange(rgb[y0:y1, d:-d], (150, 150, 145), (255, 255, 255))
        mask[top+y0:top+y1, d:-d] = cv2.bitwise_and(white, cv2.inRange(contrast, 17, 255))

    # Fixed chase camera. Exclude the body, mirrors and outside scenery.
    scale = np.array([w / 2048.0, full_height / 1152.0])
    body = [(730, 1100), (730, 795), (795, 705), (827, 655),
            (823, 611), (935, 586), (1113, 586), (1225, 611),
            (1221, 655), (1253, 705), (1318, 795), (1318, 1100)]
    cv2.fillPoly(mask, [np.rint(body * scale).astype(np.int32)], 0)
    return mask


def capture_image():
    return process_image(take_screenshot())
