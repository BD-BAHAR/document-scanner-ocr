import io
import json
import requests
import streamlit as st
from PIL import Image, ImageDraw

# If running via docker compose, the API hostname is the service name: "api"
DEFAULT_API_URL = "http://api:8000"

st.set_page_config(page_title="Document Scanner + OCR", layout="wide")
st.title("📄 Document Scanner + OCR Demo")

api_url = st.sidebar.text_input("API base URL", value=DEFAULT_API_URL)
mode = st.sidebar.selectbox("Scan mode", ["bw", "color"], index=0)
psm = st.sidebar.selectbox("OCR PSM", [3, 4, 6, 11], index=2)
show_boxes = st.sidebar.checkbox("Show OCR bounding boxes", value=True)

uploaded = st.file_uploader("Upload a document image (JPG/PNG)", type=["jpg", "jpeg", "png"])

def overlay_boxes(pil_img: Image.Image, words: list) -> Image.Image:
    img = pil_img.convert("RGB")
    draw = ImageDraw.Draw(img)
    for w in words:
        box = w.get("box", {})
        x, y, bw, bh = box.get("x", 0), box.get("y", 0), box.get("w", 0), box.get("h", 0)
        if bw > 0 and bh > 0:
            draw.rectangle([x, y, x + bw, y + bh], width=2)
    return img

if uploaded is None:
    st.info("Upload an image to get started.")
    st.stop()

img_bytes = uploaded.read()

col1, col2 = st.columns(2)

with st.spinner("Calling /scan ..."):
    scan_resp = requests.post(
        f"{api_url}/scan",
        params={"mode": mode},
        files={"file": (uploaded.name, img_bytes, uploaded.type)},
        timeout=60,
    )

if scan_resp.status_code != 200:
    st.error(f"/scan failed ({scan_resp.status_code}): {scan_resp.text}")
    st.stop()

scanned_bytes = scan_resp.content
scanned_img = Image.open(io.BytesIO(scanned_bytes))

with st.spinner("Calling /ocr ..."):
    ocr_resp = requests.post(
        f"{api_url}/ocr",
        params={"psm": psm},
        files={"file": (uploaded.name, scanned_bytes, "image/png")},  # OCR on scanned output
        timeout=60,
    )

if ocr_resp.status_code != 200:
    st.error(f"/ocr failed ({ocr_resp.status_code}): {ocr_resp.text}")
    st.stop()

ocr_json = ocr_resp.json()
full_text = ocr_json.get("full_text", "")
words = ocr_json.get("words", [])

with col1:
    st.subheader("Original")
    st.image(Image.open(io.BytesIO(img_bytes)), use_container_width=True)

with col2:
    st.subheader("Scanned")
    if show_boxes and words:
        boxed = overlay_boxes(scanned_img, words)
        st.image(boxed, use_container_width=True)
    else:
        st.image(scanned_img, use_container_width=True)

st.subheader("OCR Text")
st.text_area("Extracted text", value=full_text, height=220)

with st.expander("OCR JSON (words + boxes + confidence)"):
    st.code(json.dumps(ocr_json, indent=2), language="json")

st.download_button(
    "⬇️ Download scanned PNG",
    data=scanned_bytes,
    file_name="scanned.png",
    mime="image/png",
)
