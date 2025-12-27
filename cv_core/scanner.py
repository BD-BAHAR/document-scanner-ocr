from __future__ import annotations
import cv2
import numpy as np


def _order_points(pts: np.ndarray) -> np.ndarray:
    # pts shape: (4, 2)
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    rect[0] = pts[np.argmin(s)]      # top-left
    rect[2] = pts[np.argmax(s)]      # bottom-right
    rect[1] = pts[np.argmin(diff)]   # top-right
    rect[3] = pts[np.argmax(diff)]   # bottom-left
    return rect


def _four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    rect = _order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = int(max(widthA, widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = int(max(heightA, heightB))

    dst = np.array(
        [[0, 0], [maxWidth - 1, 0], [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]],
        dtype="float32",
    )

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped


def scan_document(
    image_bgr: np.ndarray,
    output: str = "bw",        # "bw" or "color"
    resize_height: int = 900,  # speed/robustness tradeoff
) -> np.ndarray:
    """
    Returns a 'scanned' document image (BGR for color, single-channel for bw).
    Raises ValueError if no document contour is found.
    """
    orig = image_bgr.copy()

    # Resize for faster contour detection
    h, w = image_bgr.shape[:2]
    scale = resize_height / float(h)
    resized = cv2.resize(image_bgr, (int(w * scale), resize_height))

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(gray, 75, 200)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    doc_cnt = None
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            doc_cnt = approx
            break

    if doc_cnt is None:
        raise ValueError("No document-like contour found. Try a clearer image or better lighting.")

    # Map contour points back to original image coordinates
    pts = doc_cnt.reshape(4, 2).astype("float32") / scale

    warped = _four_point_transform(orig, pts)

    if output == "color":
        # mild cleanup for readability
        warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        warped_gray = cv2.GaussianBlur(warped_gray, (3, 3), 0)
        warped = cv2.cvtColor(warped_gray, cv2.COLOR_GRAY2BGR)
        return warped

    # "bw" mode: adaptive threshold like scanner
    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    warped_gray = cv2.GaussianBlur(warped_gray, (3, 3), 0)
    scanned = cv2.adaptiveThreshold(
        warped_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10
    )
    return scanned
