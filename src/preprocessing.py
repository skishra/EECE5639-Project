import cv2
import numpy as np


def load_xray(image_path):
    """Load a grayscale X-ray preserving its original bit depth."""

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_UNCHANGED
    )

    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    if image.ndim != 2:
        raise ValueError("Expected a grayscale image.")

    return image


def normalize_minmax(image):
    """Convert grayscale image to uint8 using min-max scaling."""

    return cv2.normalize(
        image,
        None,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
        dtype=cv2.CV_8U
    )


def gaussian_filter(image, kernel_size=3, sigma=0.8):
    """Apply Gaussian smoothing."""

    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        sigmaX=sigma
    )


def median_filter(image, kernel_size=3):
    """Apply median filtering."""

    return cv2.medianBlur(image, kernel_size)


def enhance_contrast(image, clip_limit=2.0, tile_size=(8, 8)):
    """Apply CLAHE contrast enhancement."""

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_size
    )

    return clahe.apply(image)


def detect_sobel(image):
    """Calculate horizontal, vertical, and magnitude gradients."""

    gx = cv2.Sobel(
        image, cv2.CV_64F, 1, 0, ksize=3
    )

    gy = cv2.Sobel(
        image, cv2.CV_64F, 0, 1, ksize=3
    )

    magnitude = cv2.magnitude(gx, gy)

    return gx, gy, magnitude


def detect_canny(image, low=50, high=150):
    """Generate a binary Canny edge map."""

    return cv2.Canny(
        image,
        threshold1=low,
        threshold2=high,
        apertureSize=3,
        L2gradient=True
    )


def preprocess_xray(image):
    """Run the complete Level 1 preprocessing pipeline."""

    normalized = normalize_minmax(image)

    filtered = gaussian_filter(
        normalized,
        kernel_size=3,
        sigma=0.8
    )

    enhanced = enhance_contrast(
        filtered,
        clip_limit=2.0,
        tile_size=(8, 8)
    )

    gx, gy, magnitude = detect_sobel(enhanced)

    canny = detect_canny(
        enhanced,
        low=50,
        high=150
    )

    return {
        "normalized": normalized,
        "filtered": filtered,
        "enhanced": enhanced,
        "sobel_x": gx,
        "sobel_y": gy,
        "sobel_magnitude": magnitude,
        "canny": canny
    }