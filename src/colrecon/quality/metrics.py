"""Frame‑quality metric utilities.

These functions are intentionally lightweight – they rely only on OpenCV
and NumPy, which are already available in the environment.  Real‑world
implementations would use more sophisticated heuristics, but the current
metrics are sufficient for the prototype and for driving the quality‑gate
logic.
"""

import cv2
import numpy as np

__all__ = ["blur_score", "specular_ratio", "contact_ratio"]


def blur_score(image: np.ndarray) -> float:
    """Return a blur metric based on the variance of the Laplacian.

    A higher value means a sharper image; lower values indicate blur.
    The raw variance is returned – callers can compare against a threshold
    defined in the config (``max_blur_score``).
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    variance = lap.var()
    return float(variance)


def specular_ratio(image: np.ndarray, intensity_thresh: int = 240, sat_thresh: int = 30) -> float:
    """Estimate the proportion of specular (bright, low‑saturation) pixels.

    Parameters
    ----------
    image : np.ndarray
        RGB image.
    intensity_thresh : int
        Pixels brighter than this (0‑255) are considered candidates.
    sat_thresh : int
        Saturation below this value marks a pixel as specular.
    """
    # Convert to HSV – V gives intensity, S gives saturation.
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    v = hsv[:, :, 2]
    s = hsv[:, :, 1]
    specular_mask = (v >= intensity_thresh) & (s <= sat_thresh)
    ratio = specular_mask.mean()
    return float(ratio)


def contact_ratio(image: np.ndarray, dark_thresh: int = 30) -> float:
    """Very naive estimate of lumen‑wall contact.

    In colonoscopy videos a large dark region usually corresponds to the
    lumen, while bright regions often indicate contact with the colon wall.
    This function simply measures the fraction of pixels that are *very*
    dark – a high fraction suggests that the camera is looking straight down
    the lumen (good) while a low fraction may hint at contact with the wall.
    The return value is between 0 and 1.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    dark_pixels = (gray <= dark_thresh).mean()
    return float(dark_pixels)
