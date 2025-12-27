# Document Scanner + OCR (OpenCV + FastAPI + Streamlit + Docker)

Production-style Computer Vision mini-product: scan a document photo (perspective correction + enhancement) and extract text with OCR (Tesseract). Includes a FastAPI backend and Streamlit demo UI. Fully Dockerized.

## Features
- Document scanning via contour detection + homography warp
- Scan enhancement (adaptive threshold) for scanner-like output
- OCR returns text + word-level bounding boxes + confidence
- FastAPI + Swagger docs
- Streamlit UI (upload → scan preview → OCR preview + box overlay)
- Docker Compose (one command run)

## Demo
<img width="2227" height="1100" alt="image" src="https://github.com/user-attachments/assets/c37fd676-7729-4c92-a889-a8b81fc27c58" />

- `screenshots/ui.png` (original vs scanned)
- `screenshots/ocr_boxes.png` (boxes overlay)

## Quickstart (Docker)
```bash
docker compose up --build


UI: http://localhost:8501

API docs: http://localhost:8000/docs

Health: http://localhost:8000/health

API Usage
Scan

POST /scan?mode=bw|color → returns image/png

PowerShell:

curl.exe -X POST "http://localhost:8000/scan?mode=bw" -F "file=@C:\path\to\doc.jpg" --output scanned.png

OCR

POST /ocr?psm=6 → returns JSON with full_text and words[] (box + confidence)

PowerShell:

curl.exe -X POST "http://localhost:8000/ocr?psm=6" -F "file=@C:\path\to\doc.jpg"

How it works

Grayscale + blur

Canny edges

Find largest 4-point contour (document boundary)

Perspective transform (homography warp)

Enhance (adaptive threshold)

OCR on scanned output → text + boxes

Tech Stack

OpenCV, Tesseract/pytesseract, FastAPI/Uvicorn, Streamlit, Docker/Compose

Project structure
api/            # FastAPI service
cv_core/        # scanning + OCR utilities
app/            # Streamlit UI
Dockerfile.api
Dockerfile.app
docker-compose.yml

Limitations

Works best with clear document boundaries and good lighting.

Curved pages or cluttered backgrounds may reduce contour detection accuracy.

Roadmap

 Add /scan_ocr combined endpoint

 Add pytest tests + sample images

 Add benchmark script (latency per image)

 Add cloud deployment guide
