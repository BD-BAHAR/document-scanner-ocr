from fastapi import FastAPI, UploadFile, File, Query
from fastapi.responses import Response, JSONResponse

import numpy as np
import cv2

from cv_core.scanner import scan_document
from cv_core.ocr import run_ocr

app = FastAPI(
    title="Document Scanner + OCR API",
    description="Scan documents and extract text using OpenCV + Tesseract",
    version="1.0.0",
)


# -------------------------
# Health check
# -------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


# -------------------------
# Document Scanner Endpoint
# -------------------------
@app.post("/scan")
async def scan(
    file: UploadFile = File(...),
    mode: str = Query("bw", description="Output mode: bw or color"),
):
    content = await file.read()

    # Decode image bytes -> OpenCV BGR
    np_img = np.frombuffer(content, dtype=np.uint8)
    img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    if img is None:
        return JSONResponse(
            {"error": "Could not decode image. Please upload a JPG or PNG document image."},
            status_code=400,
        )

    try:
        scanned = scan_document(img, output=mode)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=422)

    # Encode result -> PNG bytes
    if scanned.ndim == 2:
        ok, out = cv2.imencode(".png", scanned)   # grayscale
    else:
        ok, out = cv2.imencode(".png", scanned)   # color

    if not ok:
        return JSONResponse({"error": "Failed to encode output image."}, status_code=500)

    return Response(
        content=out.tobytes(),
        media_type="image/png",
    )


# -------------------------
# OCR Endpoint
# -------------------------
@app.post("/ocr")
async def ocr(
    file: UploadFile = File(...),
    psm: int = Query(
        6,
        description="Tesseract Page Segmentation Mode (common: 3, 4, 6, 11)",
    ),
):
    content = await file.read()

    # Decode image bytes -> OpenCV BGR
    np_img = np.frombuffer(content, dtype=np.uint8)
    img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    if img is None:
        return JSONResponse(
            {"error": "Could not decode image. Please upload a JPG or PNG containing text."},
            status_code=400,
        )

    result = run_ocr(img, psm=psm)
    return result
