# app/main.py

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import cv2
import numpy as np
import tempfile
from pydantic import BaseModel
import os
import pytesseract
from PIL import Image
from openai import OpenAI
import re
import json
import os
from dotenv import load_dotenv
load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8080"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the static folder for frontend HTML
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def homepage():
    return FileResponse("static/index.html")


# Hardcoded known width of reference object (credit card)
REF_WIDTH_MM = 85.6


class Dimensions(BaseModel):
    width_mm: float
    height_mm: float


# ---------------------------
# IMAGE PROCESSING HELPERS
# ---------------------------

def read_image(file: UploadFile):
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(file.file.read())
        tmp_path = tmp.name
    image = cv2.imread(tmp_path)
    return image


def detect_boxes(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )

    contours, _ = cv2.findContours(
        thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 500]

    # Filter by aspect ratio
    boxes = [b for b in boxes if 0.2 < (b[2] / b[3]) < 5.0]

    boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)

    if len(boxes) < 2:
        raise ValueError("Could not detect both reference card and package.")

    return boxes[0], boxes[1]   # package_box, card_box


def calculate_dimensions(card_box, package_box):
    card_pixel_width = card_box[2]
    scale = REF_WIDTH_MM / card_pixel_width
    width_mm = package_box[2] * scale
    height_mm = package_box[3] * scale
    return width_mm, height_mm


def extract_text_from_image(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    text = pytesseract.image_to_string(pil_image)
    return text.strip()


def format_address_lines(address_list: list[str]) -> list[str]:
    return [addr.replace("\n", ", ").replace(" ,", ",").strip() for addr in address_list]

# ---------------------------
# AI ADDRESS EXTRACTION (GPT‑3.5)
# ---------------------------


def extract_addresses_with_gpt(text: str) -> list:
    api_key = os.getenv("OPENAI_API_KEY")
    # api_key = ""
    if not api_key:
        print("⚠️ Missing OPENAI_API_KEY!")
        return []

    client = OpenAI(api_key=api_key)

    prompt = f"""
Extract ONLY complete postal addresses from this text.
Return strictly a JSON array of strings.

TEXT:
\"\"\"{text}\"\"\"
"""

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You extract postal addresses from text."},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )

        result_text = response.choices[0].message.content.strip()

        # Try to extract JSON part manually
        try:
            # Case 1: full valid JSON
            return format_address_lines(json.loads(result_text))
        except json.JSONDecodeError:
            # Case 2: extract JSON-looking string from mixed content
            match = re.search(r'\[.*\]', result_text, re.DOTALL)
            if match:
                try:
                    return format_address_lines(json.loads(match.group()))
                except json.JSONDecodeError:
                    pass

            print("⚠️ Invalid JSON returned:\n", result_text)
            return []

    except Exception as e:
        print("OpenAI API Error:", e)
        return []


def extract_dimensions_with_gpt(text: str) -> dict:
    """
    Returns a dict like:
    {
        "length_cm": 30.0,
        "width_cm": 20.0,
        "height_cm": 10.0
    }
    or {} if nothing found.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return {}

    client = OpenAI(api_key=api_key)

    prompt = f"""
Extract ONLY package dimensions from the text below.
Possible formats include:
- 30x20x10 cm
- 40 × 15 × 12
- L:45cm W:30cm H:22cm
- Length 50, Width 30, Height 20
- Dimensions: 20 x 25 x 30

Return a JSON object with numeric values in centimeters:
{{
  "length_cm": 0,
  "width_cm": 0,
  "height_cm": 0
}}

If not found, return {{}}

TEXT:
\"\"\"{text}\"\"\"
"""

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "Extract package dimensions from text."},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )

        result_text = response.choices[0].message.content.strip()

        # Try JSON parse
        try:
            return json.loads(result_text)
        except json.JSONDecodeError:
            # Extract JSON-like part
            match = re.search(r'\{.*\}', result_text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except:
                    return {}

        return {}

    except Exception as e:
        print("Dimension GPT error:", e)
        return {}


@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    try:
        image = read_image(file)

        # Attempt dimension detection
        try:
            package_box, card_box = detect_boxes(image)
            width_mm, height_mm = calculate_dimensions(card_box, package_box)
            width_cm = round(width_mm / 10, 2)
            height_cm = round(height_mm / 10, 2)
        except Exception:
            width_cm = None
            height_cm = None
            package_box = None
            card_box = None

        # OCR text extraction
        extracted_text = extract_text_from_image(image)

        # AI-powered address extraction
        # ai_addresses = ["Breslauer Platz 4, 50668 Cologne, Germany",
        #                 "Lindenstrasse 50, 60314 Frankfurt Am Main, Germany"]
        ai_addresses = extract_addresses_with_gpt(
            extracted_text) if extracted_text else []

        # AI-powered text-based dimension extraction
        ai_dimensions = extract_dimensions_with_gpt(
            extracted_text) if extracted_text else {}

        return JSONResponse({
            "width_cm": width_cm,
            "height_cm": height_cm,
            "package_box": list(package_box) if package_box else None,
            "reference_box": list(card_box) if card_box else None,
            "extracted_text": extracted_text,
            "ai_detected_addresses": ai_addresses,
            "ai_dimensions": ai_dimensions,
        })

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
