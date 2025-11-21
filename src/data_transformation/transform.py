import cv2
import numpy as np

def rgb_to_gray(frame):
    """Convert RGB frame (96x96x3) to grayscale 96x96."""
    return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

def normalize(frame):
    """Normalize pixel values from 0–255 to 0–1."""
    return frame.astype(np.float32) / 255.0

def resize(frame, size=(84, 84)):
    """Resize frame for preprocessing."""
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
