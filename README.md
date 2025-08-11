# Form-16 Data Extraction Tool

A machine learning-powered application that automatically extracts key information from Form-16 tax documents using computer vision and AI techniques.

## Overview

This project combines YOLOv10m object detection with Google Document AI for precise extraction of tax information from Form-16 documents. The application features:

- **AI-powered field detection**: Trained on 256 annotated Form-16 documents
- **Accurate text extraction**: Google Document AI for high-quality OCR
- **User-friendly interface**: Clean Streamlit frontend for easy document upload and results viewing
- **Multiple format support**: Process both PDF and image files (JPG, PNG)

## Architecture

The system consists of three main components:

1. **YOLOv10m Model**: Specialized object detection model trained to identify Form-16 fields
2. **Document AI**: Google Cloud's OCR engine for text extraction
3. **Web Interface**: Streamlit-based frontend for user interaction

## Prerequisites

- Python 3.8+
- YOLOv10m model file (`best.pt`)
- Available in the Google Drive (https://drive.google.com/file/d/1z_GupfvTG6iPvGMafr9k33MDPwTKkkBR/view?usp=drive_link)
- Google Cloud credentials
- Streamlit
- FastAPI (for API endpoint)

## Installation

```bash
# Clone the repository
git clone https://gitlab.searce.com/applied-ai/wings2025.git
cd form16-extraction

# Install dependencies
pip install -r requirements.txt

# Set up Google Cloud credentials
export GOOGLE_APPLICATION_CREDENTIALS="path/to/service_account.json"
```

## Usage

### Running the API server

```bash
uvicorn final:app --reload
```

### Running the Streamlit interface

```bash
streamlit run app.py
```

Once running, access the web interface at http://localhost:8501

## Model Training

The YOLOv10m model was trained on 256 annotated Form-16 documents with the following split:
- Training: 80% (205 images)
- Validation: 10% (26 images)
- Testing: 10% (25 images)

The model was trained to detect 14 key fields including PAN numbers, TAN numbers, salary details, and more.

Model Was Trained Using the following Command :

```

!yolo detect train model=yolov10m.pt data=/content/dataset/YOLO_Images_new_1/data.yaml epochs=50 imgsz=640 batch=16 device=0

```

## Project Structure

```
form16-extraction/
├── final.py                # FastAPI backend
├── app.py           # Streamlit frontend
├── requirements.txt      # Dependencies
├── best.pt               # Trained YOLOv10m model
├── service_account.json  # Google Cloud credentials
└── README.md             # This file
```

## API Reference

The application exposes a FastAPI endpoint at `/process-document/` that accepts POST requests with Form-16 documents.

Example curl request:
```bash
curl -X POST -F "file=@/path/to/form16.pdf" http://localhost:8000/process-document/
```

Response format:
```json
{
  "PAN Number": "ABCDE1234F",
  "Deducter PAN Number": "PQRST5678Z",
  "Deducter TAN Number": "BLRD12345A",
  "Assessment Year": "2023-24",
  "Gross Salary": "1000000",
  "Net Salary": "850000",
  "Total tax payable": "85000",
  ...
}
```
## Documentations Available At

https://docs.google.com/document/d/1fqvMW93KsYcZMGjbI3Xorsiaz4T8JAtp7PebZ-g0Aq0/edit?usp=sharing

## Contributors
Krishna Popat