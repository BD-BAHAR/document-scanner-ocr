from __future__ import annotations
from typing import Dict, Any
import cv2
import numpy as np
import pytesseract


def preprocess_for_ocr(img_bgr: np.ndarray) -> np.ndarray:
    """
    Convert to a clean binary-like image to improve OCR.
    Returns single-channel uint8 image.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # Otsu binarization (good default)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # If background is dark and text is light, invert
    if np.mean(th) < 127:
        th = cv2.bitwise_not(th)

    return th


def run_ocr(img_bgr: np.ndarray, psm: int = 6) -> Dict[str, Any]:
    """
    Returns:
      - full_text: extracted text
      - words: list of {text, conf, box:{x,y,w,h}}
    """
    proc = preprocess_for_ocr(img_bgr)

    config = f"--oem 3 --psm {psm}"
    full_text = pytesseract.image_to_string(proc, config=config)

    data = pytesseract.image_to_data(proc, config=config, output_type=pytesseract.Output.DICT)

    words = []
    n = len(data.get("text", []))
    for i in range(n):
        txt = (data["text"][i] or "").strip()
        conf_str = data.get("conf", ["-1"])[i]

        # Some Tesseract builds return conf as string/float; normalize
        try:
            conf = float(conf_str)
        except Exception:
            conf = -1.0

        if txt == "" or conf < 0:
            continue

        x, y, w, h = int(data["left"][i]), int(data["top"][i]), int(data["width"][i]), int(data["height"][i])
        words.append(
            {
                "text": txt,
                "conf": conf,
                "box": {"x": x, "y": y, "w": w, "h": h},
            }
        )

    return {"full_text": full_text, "words": words}
