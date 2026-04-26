# omni_input_backend

## run app

uvicorn app.main:app --reload

## Install tessaract OCR locally

pip install pytesseract pillow
sudo apt install tesseract-ocr

## Install spacy and English NLP model locally

pip install spacy
python3 -m spacy download en_core_web_lg
