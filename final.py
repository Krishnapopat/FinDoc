import cv2
import json
import os
import pdf2image
import numpy as np
import glob
import pandas as pd
from fastapi import FastAPI, UploadFile, File
from google.cloud import documentai_v1beta3 as documentai
from io import BytesIO
from datetime import datetime

# ✅ FastAPI App
app = FastAPI()

# ✅ YOLO Model Path
YOLO_MODEL_PATH = "best.pt"

# ✅ Excel Results File Path
RESULTS_FILE = "form16_extraction_results.xlsx"

# ✅ Google Cloud Authentication
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "service_account.json"

# ✅ Initialize Google Document AI Client
client = documentai.DocumentProcessorServiceClient()

# ✅ Field Names Mapped to Class IDs
FIELD_NAMES = {
    0: "Aggregate",
    1: "Assessment Year",
    2: "Certificate Number",
    3: "Deducter PAN Number",
    4: "Deducter TAN Number",
    5: "Gross Salary",
    6: "Last Updated",
    7: "Name & Address_Employee",
    8: "Name & Address_Employer",
    9: "Net Salary",
    10: "PAN Number",
    11: "Period with Employer",
    12: "Quarter",
    13: "Total tax payable"
}

# ✅ Step 1️⃣: Run YOLO to Detect Fields on Image
def run_yolo(image_path):
    os.system(f'yolo detect predict model="{YOLO_MODEL_PATH}" source="{image_path}" save_txt=True save_conf=True')

    # ✅ Dynamically find the latest YOLO output directory
    yolo_output_dirs = sorted(glob.glob("/Users/krishna.popat/Desktop/Task_4/wings2025/runs/detect/predict*/"), key=os.path.getmtime, reverse=True)
    latest_output_dir = yolo_output_dirs[0] if yolo_output_dirs else None

    if not latest_output_dir:
        print("⚠️ No YOLO prediction directory found!")
        return None

    # ✅ Get the correct label file based on the image filename
    label_txt_path = os.path.join(latest_output_dir, "labels", f"{os.path.basename(image_path).split('.')[0]}.txt")

    return label_txt_path if os.path.exists(label_txt_path) else None

# ✅ Step 2️⃣: Read YOLO Output and Convert to JSON
def read_yolo_output(txt_path, image_shape):
    img_h, img_w, _ = image_shape
    data = []

    with open(txt_path, "r") as file:
        lines = file.readlines()

    for i, line in enumerate(lines):
        parts = line.strip().split()
        
        # ✅ Handle cases where YOLO outputs 5 or 6 values
        if len(parts) == 6:
            class_id, x_center, y_center, width, height, confidence = map(float, parts)
        elif len(parts) == 5:
            class_id, x_center, y_center, width, height = map(float, parts)
            confidence = 1.0  # Assume full confidence if missing
        else:
            print(f"⚠️ Unexpected YOLO output format: {line}")
            continue

        x_min = int((x_center - width / 2) * img_w)
        y_min = int((y_center - height / 2) * img_h)
        x_max = int((x_center + width / 2) * img_w)
        y_max = int((y_center + height / 2) * img_h)

        data.append({
            "id": i,
            "field_name": FIELD_NAMES.get(int(class_id), f"Unknown_{class_id}"),
            "bounding_box": {"x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max},
            "confidence": confidence
        })

    return data

# ✅ Step 3️⃣: Extract Full Text from Document AI
def extract_text_from_full_image(image):
    # Convert image to bytes
    _, encoded_image = cv2.imencode(".jpg", image)
    image_bytes = encoded_image.tobytes()

    # Send full image to Document AI
    request = documentai.ProcessRequest(
        name="YOUR DOCUMENT AI PROCESSOR NAME",
        raw_document=documentai.RawDocument(content=image_bytes, mime_type="image/jpeg")
    )
    result = client.process_document(request=request)

    # ✅ Extract text using text offsets
    document_text = result.document.text  # Full extracted text
    document_texts = []

    for entity in result.document.pages[0].tokens:
        if not entity.layout.text_anchor.text_segments:
            continue  # Skip if no text segments

        start_offset = entity.layout.text_anchor.text_segments[0].start_index
        end_offset = entity.layout.text_anchor.text_segments[0].end_index
        extracted_text = document_text[start_offset:end_offset]

        bounding_box = entity.layout.bounding_poly.vertices
        bbox = {
            "x_min": min(v.x for v in bounding_box),
            "y_min": min(v.y for v in bounding_box),
            "x_max": max(v.x for v in bounding_box),
            "y_max": max(v.y for v in bounding_box)
        }

        document_texts.append({"text": extracted_text, "bounding_box": bbox})

    return document_texts

def clean_field_text_regex(field_name, text):
    """Use enhanced regular expressions for more thorough text cleaning"""
    import re
    
    # Handle empty or N/A cases first
    if not text or text == "N/A":
        return text
    
    # Dictionary of regex patterns with more specific handling
    regex_patterns = {
        "PAN Number": [r"PAN\s+of\s+the\s+Employee\s*:?\s*", r"PAN\s+Number\s*:?\s*"],
        "Deducter PAN Number": [r"PAN\s+of\s+the\s+Deductor\s*:?\s*"],
        "Deducter TAN Number": [r"TAN\s+of\s+the\s+Deductor\s*:?\s*"],
        "Certificate Number": [r"Certificate\s+No\.\s*:?\s*", r"Certificate\s+Number\s*:?\s*"],
        "Assessment Year": [r"Asse[s]*ment\s+Year\s*:?\s*"],  # Handles misspelling "Assement"
        "Period with Employer": [r"Period\s+with\s+the\s+Employer\s+From\s*:?\s*", r"Period\s+with\s+the\s+F.*$"],  # Handles truncated text
        "Last Updated": [r"Last\s+[Uu]pdated\s+on\s*:?\s*"],
        "Name & Address_Employee": [r"Name\s+and\s+[Aa]ddress\s+of\s+the\s+Employee\s*:?\s*"],
        "Name & Address_Employer": [r"Name\s+and\s+[Aa]ddress\s+of\s+the\s+Employer\s*:?\s*"],
        "Quarter": [r"Quarter\s*\(\s*s\s*\)\s*:?\s*", r"Quarter\s*\(\s*s\s*\)\s*:?\s*"],
        "Total tax payable": [r"Total\s+[Tt]ax\s+[Pp]ayable\s*:?\s*"],
        "Gross Salary": [r"Gross\s+Salary\s*:?\s*"],
        "Net Salary": [r"Net\s+Salary\s*:?\s*"],
        "Aggregate": [r"Aggregate\s*:?\s*"]
    }
    
    # Special case field-specific processing
    special_processing = {
        "Period with Employer": lambda t: re.sub(r"Period\s+with\s+the.*$", "", t),  # Remove everything after "Period with the"
        "Assessment Year": lambda t: t.replace("Assement Year", "").replace("Assessment Year", "").strip()  # Handle both spellings
    }
    
    # If the field isn't in our dictionary, return the text as is
    if field_name not in regex_patterns:
        return text.strip()
    
    # Apply all regex patterns for this field
    for pattern in regex_patterns[field_name]:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    
    # Apply special processing if needed
    if field_name in special_processing:
        text = special_processing[field_name](text)
    
    # Final cleanup - remove any leftover field name text that might not be caught by regex
    if field_name in text:
        text = text.replace(field_name, "").strip()
    
    # Remove trailing field references that might appear at the end
    text = re.sub(r"\s+[Pp]eriod\s+with\s+the.*$", "", text)
    
    # Remove any trailing punctuation and whitespace
    text = text.rstrip(":,;.- \t")
    
    return text.strip()

def match_yolo_with_document_ai(yolo_data, document_texts):
    extracted_data = {}  # Dictionary to store only unique field names
    buffer_px = 10  # Increased buffer for bounding box overlap
    
    # Process fields in a specific order (process more specific fields first)
    sorted_yolo_data = sorted(yolo_data, key=lambda x: len(x["field_name"]), reverse=True)
    
    for yolo_item in sorted_yolo_data:
        field_name = yolo_item["field_name"]
        x_min, y_min, x_max, y_max = yolo_item["bounding_box"].values()

        # Find matching text from Document AI with increased buffer
        matched_texts = [
            text_item["text"]
            for text_item in document_texts
            if (text_item["bounding_box"]["x_min"] >= x_min - buffer_px and
                text_item["bounding_box"]["y_min"] >= y_min - buffer_px and
                text_item["bounding_box"]["x_max"] <= x_max + buffer_px and
                text_item["bounding_box"]["y_max"] <= y_max + buffer_px)
        ]

        extracted_text = " ".join(matched_texts) if matched_texts else "N/A"
        
        # Extra check: if the extracted text is extremely short, it might be incomplete
        if len(extracted_text) < 5 and extracted_text != "N/A":
            # Try with a larger buffer
            larger_buffer = 20
            matched_texts = [
                text_item["text"]
                for text_item in document_texts
                if (text_item["bounding_box"]["x_min"] >= x_min - larger_buffer and
                    text_item["bounding_box"]["y_min"] >= y_min - larger_buffer and
                    text_item["bounding_box"]["x_max"] <= x_max + larger_buffer and
                    text_item["bounding_box"]["y_max"] <= y_max + larger_buffer)
            ]
            extracted_text = " ".join(matched_texts) if matched_texts else extracted_text
        
        # Clean up text using the enhanced regex-based function
        cleaned_text = clean_field_text_regex(field_name, extracted_text)
        
        # Post-processing for specific fields
        if field_name == "Period with Employer" and "Period with the" in cleaned_text:
            # Additional cleaning for truncated text
            cleaned_text = cleaned_text.split("Period with the")[0].strip()
        
        # Store only the first occurrence of each field name
        if field_name not in extracted_data:
            extracted_data[field_name] = cleaned_text

    return extracted_data

# Function to validate and post-process the extracted data
def post_process_data(extracted_data):
    """Additional validation and cleaning of the final extracted data"""
    
    # Check each field for known issues and fix them
    for field_name, value in extracted_data.items():
        # Fix truncated Period with Employer field
        if field_name == "Period with Employer" and "Period with the" in value:
            extracted_data[field_name] = value.split("Period with the")[0].strip()
        
        # Fix Assessment Year field with misspellings
        if field_name == "Assessment Year":
            # Remove any variation of "Assessment Year" or "Assement Year"
            extracted_data[field_name] = (value.replace("Assessment Year", "")
                                                .replace("Assement Year", "")
                                                .strip())
        
        # Remove field name if it accidentally appears in the value
        if field_name in value:
            extracted_data[field_name] = value.replace(field_name, "").strip()
    
    return extracted_data

# ✅ NEW FUNCTION: Save results to Excel file
def save_to_excel(filename, extracted_data):
    """Save extraction results to Excel file"""
    # Create columns for the Excel file
    columns = ["Document Name"] + list(FIELD_NAMES.values())
    
    # Check if file exists
    file_exists = os.path.isfile(RESULTS_FILE)
    
    if file_exists:
        # Read existing file
        df_existing = pd.read_excel(RESULTS_FILE)
    else:
        # Create new DataFrame with headers
        df_existing = pd.DataFrame(columns=columns)
    
    # Create a new row with the document name and extracted data
    new_row = {"Document Name": filename}
    
    # Add extracted data to the row, using N/A for missing fields
    for field_name in FIELD_NAMES.values():
        new_row[field_name] = extracted_data.get(field_name, "N/A")
    
    # Append the new row to the existing DataFrame
    df_new = pd.DataFrame([new_row])
    df_updated = pd.concat([df_existing, df_new], ignore_index=True)
    
    # Save to Excel
    df_updated.to_excel(RESULTS_FILE, index=False)
    
    print(f"✅ Results saved to {RESULTS_FILE}")
    return True

# Update the process_document function to include post-processing
def process_document(file_bytes, file_type, filename):
    result = {}
    
    if file_type == "pdf":
        images = convert_pdf_to_images(file_bytes)
    else:
        image = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("⚠️ Invalid image file!")
        images = [image]

    for image in images:
        temp_image_path = "temp_image.jpg"
        cv2.imwrite(temp_image_path, image)

        # YOLO: Detect Bounding Boxes
        label_txt_path = run_yolo(temp_image_path)
        if not label_txt_path:
            print("⚠️ No bounding boxes detected by YOLO!")
            continue

        yolo_data = read_yolo_output(label_txt_path, image.shape)
        document_texts = extract_text_from_full_image(image)
        
        # Update the result dictionary with new data
        page_data = match_yolo_with_document_ai(yolo_data, document_texts)
        result.update(page_data)
    
    # Apply final post-processing to clean up any remaining issues
    result = post_process_data(result)
    
    # Save results to Excel file
    save_to_excel(filename, result)
    
    return result

# ✅ Step 5️⃣: Convert PDF to Image
def convert_pdf_to_images(pdf_bytes):
    images = pdf2image.convert_from_bytes(pdf_bytes)
    return [np.array(image) for image in images]

# ✅ FastAPI Endpoint for File Processing
@app.post("/process-document/")
async def process_uploaded_file(file: UploadFile = File(...)):
    file_bytes = await file.read()
    file_type = "pdf" if file.filename.lower().endswith(".pdf") else "image"

    # Pass the filename to the process_document function
    extracted_data = process_document(file_bytes, file_type, file.filename)
    
    # Format Quarter data correctly if it's a list
    if "Quarter" in extracted_data and isinstance(extracted_data["Quarter"], list):
        # Keep it as is - it's already in the desired format
        pass
        
    return extracted_data

# ✅ New route to get all results from Excel file
@app.get("/get-all-results/")
async def get_all_results():
    """Return all extraction results from the Excel file"""
    if not os.path.isfile(RESULTS_FILE):
        return {"message": "No results found. Process some documents first."}
    
    try:
        df = pd.read_excel(RESULTS_FILE)
        return df.to_dict(orient="records")
    except Exception as e:
        return {"error": f"Error reading results file: {str(e)}"}
