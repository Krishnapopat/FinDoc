import streamlit as st
import tempfile
import json
import numpy as np
import cv2
import pdf2image
from PIL import Image
import io
import requests
import pandas as pd
import os
from final import process_document

# Set page configuration
st.set_page_config(
    page_title="Form-16 Data Extraction",
    page_icon="📄",
    layout="wide"
)

# Constants
API_ENDPOINT = "http://localhost:8000/process-document/"
RESULTS_FILE = "form16_extraction_results.xlsx"

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 2rem;
    }
    .card {
        padding: 1.5rem;
        border-radius: 0.5rem;
        background-color: #F3F4F6;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #1E3A8A;
        margin-bottom: 1rem;
    }
    .info-text {
        color: #4B5563;
        font-size: 0.9rem;
    }
    .highlight {
        background-color: #DBEAFE;
        padding: 0.2rem 0.5rem;
        border-radius: 0.25rem;
    }
    .test-results {
        margin-top: 2rem;
        padding: 1rem;
        background-color: #E0F2FE;
        border-radius: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Helper functions for document display
def display_pdf(file_bytes):
    """Convert PDF to displayable images"""
    try:
        images = pdf2image.convert_from_bytes(file_bytes)
        return images[0] if images else None  # Return first page as PIL image
    except Exception as e:
        st.error(f"Error displaying PDF: {str(e)}")
        return None

def display_image(file_bytes):
    """Convert image bytes to displayable format"""
    try:
        image = Image.open(io.BytesIO(file_bytes))
        return image
    except Exception as e:
        st.error(f"Error displaying image: {str(e)}")
        return None

# Function to get and display all test results
def display_test_results():
    if not os.path.isfile(RESULTS_FILE):
        st.info("No test results available yet. Process some documents first.")
        return
    
    try:
        df = pd.read_excel(RESULTS_FILE)
        st.dataframe(df)
        
        # Add download button for the Excel file
        with open(RESULTS_FILE, "rb") as file:
            st.download_button(
                label="📊 Download Complete Results Excel",
                data=file,
                file_name="form16_extraction_results.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
    except Exception as e:
        st.error(f"Error loading test results: {str(e)}")

# Main application
st.markdown("<h1 class='main-header'>📄 Form-16 Data Extraction</h1>", unsafe_allow_html=True)

# Create tabs for Upload and Test Results
tab1, tab2 = st.tabs(["Upload Document", "Test Results"])

with tab1:
    # Short application description
    st.markdown("""
    <div class='info-text'>
        This application extracts key information from Form-16 documents using computer vision and AI. 
        Upload your document below to automatically extract fields like PAN numbers, salary details, and more.
    </div>
    """, unsafe_allow_html=True)

    # Create file uploader with better styling
    with st.container():
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<h2 class='sub-header'>Upload Document</h2>", unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Upload a Form-16 PDF or Image",
            type=["pdf", "jpg", "jpeg", "png"],
            help="Supported formats: PDF, JPG, JPEG, PNG"
        )
        
        st.markdown("<p class='info-text'>For best results, ensure your document is clear and all text is legible.</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Process document when uploaded
    if uploaded_file:
        # Display a loading spinner while processing
        with st.spinner("Processing document... This may take a moment."):
            # Determine file type
            file_type = "pdf" if uploaded_file.type == "application/pdf" else "image"
            
            # Read file bytes
            file_bytes = uploaded_file.read()
            
            # Create two columns for side-by-side layout
            col1, col2 = st.columns(2)
            
            # Left column - Display the uploaded document
            with col1:
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                st.markdown("<h2 class='sub-header'>Document Preview</h2>", unsafe_allow_html=True)
                
                # Display document based on type
                if file_type == "pdf":
                    image = display_pdf(file_bytes)
                    if image:
                        st.image(image, caption="PDF Preview (First Page)", use_container_width=True)
                else:
                    image = display_image(file_bytes)
                    if image:
                        st.image(image, caption="Uploaded Image", use_container_width=True)
                
                st.markdown("</div>", unsafe_allow_html=True)
            
            # Right column - Display extraction results
            with col2:
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                st.markdown("<h2 class='sub-header'>Extracted Information</h2>", unsafe_allow_html=True)
                
                # Process document and extract data
                try:
                    # Prepare the file for the API request
                    files = {"file": (uploaded_file.name, file_bytes, uploaded_file.type)}
                    
                    # Use the API endpoint
                    response = requests.post(API_ENDPOINT, files=files)
                    
                    if response.status_code == 200:
                        extracted_data = response.json()
                        
                        # Display data in a more user-friendly format
                        st.success("✅ Data extraction successful!")
                        
                        # Create tabs for different view options
                        result_tab1, result_tab2 = st.tabs(["Formatted View", "JSON View"])
                        
                        with result_tab1:
                            # Display key information in a more readable format
                            for field, value in extracted_data.items():
                                st.markdown(f"**{field}:** {value}")
                        
                        with result_tab2:
                            # Display raw JSON for technical users
                            st.json(extracted_data)
                        
                        # Add download button for JSON
                        json_data = json.dumps(extracted_data, indent=2)
                        st.download_button(
                            label="Download JSON",
                            data=json_data,
                            file_name=f"{uploaded_file.name}_extracted_data.json",
                            mime="application/json",
                        )
                        
                        # Notify user that results have been saved to Excel
                        st.info("📊 Results have been saved to the test results Excel file. Check the 'Test Results' tab to view all processed documents.")
                        
                    else:
                        st.error(f"⚠️ Error from API: {response.text}")
                except Exception as e:
                    st.error(f"🚨 Error during extraction: {str(e)}")
                    st.info("Try uploading a clearer document or check if the document format is compatible.")
                
                st.markdown("</div>", unsafe_allow_html=True)

    # Display instructions when no file is uploaded
    else:
        st.info("👆 Please upload a Form-16 document to begin extraction")
        
        # Example section
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<h2 class='sub-header'>How It Works</h2>", unsafe_allow_html=True)
        
        st.markdown("""
        <ol>
            <li><strong>Upload</strong> your Form-16 document (PDF or image)</li>
            <li>The system <strong>automatically processes</strong> the document using AI</li>
            <li><strong>View the extracted data</strong> in a structured format</li>
            <li><strong>Download the results</strong> as JSON for further use</li>
            <li>All results are <strong>automatically saved</strong> to an Excel file for batch analysis</li>
        </ol>
        
        <p class='info-text'>This application extracts key fields including:</p>
        <ul class='info-text'>
            <li>PAN Numbers (Employee and Employer)</li>
            <li>TAN Number</li>
            <li>Assessment Year</li>
            <li>Salary Details (Gross, Net)</li>
            <li>Name and Address information</li>
            <li>And more...</li>
        </ul>
        """, unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)

with tab2:
    # Test Results tab
    st.markdown("<h2 class='sub-header'>Test Results</h2>", unsafe_allow_html=True)
    st.markdown("""
    <div class='info-text'>
        This tab displays all the documents processed so far and their extracted data.
        The results are automatically saved to an Excel file for easy reference and analysis.
    </div>
    """, unsafe_allow_html=True)
    
    # Display test results table
    st.markdown("<div class='test-results'>", unsafe_allow_html=True)
    display_test_results()
    st.markdown("</div>", unsafe_allow_html=True)

# Footer
st.markdown("""
<div style="text-align: center; margin-top: 3rem; padding-top: 1rem; border-top: 1px solid #ccc; color: #666;">
    Form-16 Data Extraction Tool | AI-Powered Document Processing
</div>
""", unsafe_allow_html=True)