"""OpenCV image preprocessing utilities for OCR."""

import os
import logging
import numpy as np

logger = logging.getLogger(__name__)


def preprocess_for_ocr(image_path):
    """Read an image and preprocess it for OCR.

    Steps: grayscale -> denoise -> adaptive threshold.
    Returns the processed numpy array (grayscale).
    """
    try:
        import cv2
    except ImportError:
        logger.error("OpenCV (cv2) is not installed.")
        return None

    try:
        image = cv2.imread(image_path)
        if image is None:
            logger.error(f"Could not read image: {image_path}")
            return None

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        denoised = cv2.GaussianBlur(gray, (3, 3), 0)
        # Adaptive thresholding for better OCR on varied backgrounds
        thresh = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        # Attempt deskew
        thresh = deskew_image(thresh)
        return thresh
    except Exception as e:
        logger.error(f"Image preprocessing failed: {e}")
        # Return raw grayscale as fallback
        try:
            import cv2
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            return image
        except Exception:
            return None


def deskew_image(image):
    """Correct skew in a binary/grayscale image using minAreaRect."""
    try:
        import cv2
        coords = np.column_stack(np.where(image > 0))
        if len(coords) < 50:
            return image
        rect = cv2.minAreaRect(coords)
        angle = rect[-1]
        # Normalize angle
        if angle < -45:
            angle = -(90 + angle)
        elif angle > 45:
            angle = -(angle - 90)
        else:
            angle = -angle

        if abs(angle) < 0.5:
            return image  # Negligible skew

        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            image, matrix, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )
        return rotated
    except Exception as e:
        logger.warning(f"Deskew failed, returning original: {e}")
        return image


def enhance_contrast(image):
    """Apply CLAHE to enhance contrast."""
    try:
        import cv2
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)
    except Exception as e:
        logger.warning(f"Contrast enhancement failed: {e}")
        return image


def resize_for_ocr(image, target_height=2000):
    """Resize image for optimal OCR if it is very small or very large."""
    try:
        import cv2
        h, w = image.shape[:2]
        if h < 500:
            scale = target_height / h
            new_w = int(w * scale)
            return cv2.resize(image, (new_w, target_height), interpolation=cv2.INTER_CUBIC)
        if h > 4000:
            scale = target_height / h
            new_w = int(w * scale)
            return cv2.resize(image, (new_w, target_height), interpolation=cv2.INTER_AREA)
        return image
    except Exception as e:
        logger.warning(f"Resize failed: {e}")
        return image


def convert_pdf_page_to_image(pdf_path, page_num):
    """Render a single PDF page to a numpy array using PyMuPDF.

    *page_num* is 0-indexed.
    Returns a BGR numpy array or None on failure.
    """
    try:
        import fitz
        import cv2

        doc = fitz.open(pdf_path)
        if page_num >= len(doc):
            logger.error(f"Page {page_num} out of range (PDF has {len(doc)} pages)")
            doc.close()
            return None

        page = doc[page_num]
        # 2x zoom for 300 DPI quality
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img_data = np.frombuffer(pix.samples, dtype=np.uint8)
        if pix.n == 4:  # RGBA
            img = img_data.reshape(pix.h, pix.w, 4)
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        elif pix.n == 3:  # RGB
            img = img_data.reshape(pix.h, pix.w, 3)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        else:  # Grayscale
            img = img_data.reshape(pix.h, pix.w)
        doc.close()
        return img
    except Exception as e:
        logger.error(f"Failed to convert PDF page to image: {e}")
        return None
