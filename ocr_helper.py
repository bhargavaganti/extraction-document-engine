# modular_parsing_api.py - Flexible document parsing API
import base64
import json
import os
import fitz  # PyMuPDF for PDF processing
from typing import List, Dict, Any, Optional, Union
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from mistralai import Mistral, ImageURLChunk, TextChunk
from PIL import Image
import io

app = FastAPI(title="Modular Document Parsing API", version="1.0.0")
# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)
client = Mistral(api_key=os.getenv("MISTRAL_API_KEY"))

# ── Request/Response Models ──────────────────────────────────────────
class FieldRequest(BaseModel):
    name: str = Field(..., description="Field name to extract")
    description: Optional[str] = Field(None, description="Description of what to look for")
    required: bool = Field(True, description="Whether this field is required")
    data_type: str = Field("string", description="Expected data type: string, number, date, boolean, array, object")
    is_line_items: bool = Field(False, description="Whether this field contains multiple line items/rows")
    line_item_fields: Optional[List[str]] = Field(None, description="Sub-fields for line items (e.g., ['description', 'amount'])")

class ParseRequest(BaseModel):
    fields: List[FieldRequest] = Field(..., description="List of fields to extract")
    additional_instructions: Optional[str] = Field(None, description="Additional parsing instructions")

class ParseResponse(BaseModel):
    success: bool
    extracted_data: Dict[str, Any]
    confidence_scores: Optional[Dict[str, float]] = None
    raw_text: Optional[str] = None
    errors: Optional[List[str]] = None

# ── Helper Functions ──────────────────────────────────────────────────
def convert_pdf_to_images(pdf_bytes: bytes) -> List[bytes]:
    """Convert PDF pages to images"""
    pdf_document = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []
    
    for page_num in range(pdf_document.page_count):
        page = pdf_document[page_num]
        # Convert page to image (PNG)
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom for better quality
        img_bytes = pix.tobytes("png")
        images.append(img_bytes)
    
    pdf_document.close()
    return images

def encode_image_to_base64(image_bytes: bytes, format_type: str = "png") -> str:
    """Convert image bytes to base64 data URI"""
    encoded = base64.b64encode(image_bytes).decode()
    return f"data:image/{format_type};base64,{encoded}"

def is_pdf(file_bytes: bytes) -> bool:
    """Check if file is PDF"""
    return file_bytes.startswith(b'%PDF')

def is_image(file_bytes: bytes) -> bool:
    """Check if file is an image"""
    try:
        Image.open(io.BytesIO(file_bytes))
        return True
    except:
        return False

async def extract_text_from_document(file_bytes: bytes, filename: str) -> tuple[str, List[str]]:
    """Extract text from PDF or image using Mistral OCR"""
    extracted_texts = []
    image_uris = []
    
    if is_pdf(file_bytes):
        # Convert PDF pages to images
        images = convert_pdf_to_images(file_bytes)
        for i, img_bytes in enumerate(images):
            uri = encode_image_to_base64(img_bytes, "png")
            image_uris.append(uri)
    elif is_image(file_bytes):
        # Handle single image
        # Determine image format
        img_format = filename.split('.')[-1].lower() if '.' in filename else 'jpeg'
        if img_format not in ['png', 'jpg', 'jpeg', 'gif', 'bmp']:
            img_format = 'jpeg'
        uri = encode_image_to_base64(file_bytes, img_format)
        image_uris.append(uri)
    else:
        raise ValueError("Unsupported file format. Please upload PDF or image files.")
    
    # Process each image/page with Mistral OCR
    for uri in image_uris:
        try:
            ocr_result = client.ocr.process(
                document=ImageURLChunk(image_url=uri),
                model="mistral-ocr-latest"
            )
            page_text = ocr_result.pages[0].markdown
            extracted_texts.append(page_text)
        except Exception as e:
            extracted_texts.append(f"[OCR Error on page: {e}]")
    
    # Combine all extracted text
    combined_text = "\n\n--- Page Break ---\n\n".join(extracted_texts)
    return combined_text, image_uris

def create_extraction_prompt(fields: List[FieldRequest], additional_instructions: str = None) -> str:
    """Create a prompt for field extraction"""
    field_descriptions = []
    
    for field in fields:
        desc = f"- {field.name} ({field.data_type})"
        if field.description:
            desc += f": {field.description}"
        if field.required:
            desc += " [REQUIRED]"
        if field.is_line_items and field.line_item_fields:
            desc += f" - Extract as array of objects with fields: {field.line_item_fields}"
        field_descriptions.append(desc)
    
    prompt = f"""
You are an expert document parser specializing in utility bills and invoices. Extract the following fields from the provided document:

FIELDS TO EXTRACT:
{chr(10).join(field_descriptions)}

INSTRUCTIONS:
1. Return ONLY a valid JSON object with the requested fields
2. If a field cannot be found, use null for the value
3. For dates, use YYYY-MM-DD format when possible
4. For numbers, return actual numeric values, not strings (remove currency symbols and commas)
5. Be precise and extract exactly what is requested
6. For line items, extract ALL rows/items as an array of objects
7. For utility bills, pay attention to service charges, consumption details, and billing periods
8. Extract amounts without currency symbols (e.g., "818.62 AED" becomes 818.62)
9. For arrays/line items, ensure each item is a complete object with all specified sub-fields
10. If multiple sections have similar data, extract from the most detailed/comprehensive section

{f"ADDITIONAL INSTRUCTIONS: {additional_instructions}" if additional_instructions else ""}

Return only the JSON object, no other text or formatting.
"""
    return prompt

async def parse_fields_with_llm(
    extracted_text: str, 
    image_uris: List[str], 
    fields: List[FieldRequest],
    additional_instructions: str = None
) -> Dict[str, Any]:
    """Use Mistral LLM to parse specific fields from extracted text"""
    
    prompt = create_extraction_prompt(fields, additional_instructions)
    
    # Use the first image for visual context (you could modify this to use all images)
    messages = [{
        "role": "user",
        "content": [
            ImageURLChunk(image_url=image_uris[0]) if image_uris else None,
            TextChunk(text=f"<EXTRACTED_TEXT>\n{extracted_text}\n</EXTRACTED_TEXT>\n\n{prompt}")
        ]
    }]
    
    # Filter out None values
    messages[0]["content"] = [chunk for chunk in messages[0]["content"] if chunk is not None]
    
    try:
        response = client.chat.complete(
            model="pixtral-12b-latest",
            messages=messages,
            temperature=0,
            max_tokens=2000
        )
        
        # Extract JSON from response
        response_text = response.choices[0].message.content.strip()
        
        # Try to parse JSON
        try:
            parsed_data = json.loads(response_text)
            return parsed_data
        except json.JSONDecodeError:
            # Try to extract JSON from response if it's wrapped in other text
            import re
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                raise ValueError("Could not extract valid JSON from LLM response")
                
    except Exception as e:
        raise Exception(f"LLM parsing failed: {str(e)}")

# ── API Endpoints ──────────────────────────────────────────────────────
@app.post("/parse", response_model=ParseResponse)
async def parse_document(
    file: UploadFile = File(..., description="PDF or image file to parse"),
    fields: str = Form(..., description="JSON string of fields to extract"),
    additional_instructions: Optional[str] = Form(None, description="Additional parsing instructions"),
    include_raw_text: bool = Form(False, description="Include raw extracted text in response")
):
    """
    Parse a document and extract specified fields
    
    Args:
        file: PDF or image file to parse
        fields: JSON string containing list of FieldRequest objects
        additional_instructions: Optional additional instructions for parsing
        include_raw_text: Whether to include raw extracted text in response
    """
    
    try:
        # Parse fields JSON
        try:
            fields_data = json.loads(fields)
            field_requests = [FieldRequest(**field) for field in fields_data]
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid fields JSON: {str(e)}")
        
        # Read file
        file_bytes = await file.read()
        
        # Extract text from document
        try:
            extracted_text, image_uris = await extract_text_from_document(file_bytes, file.filename)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to process document: {str(e)}")
        
        # Parse fields using LLM
        try:
            extracted_data = await parse_fields_with_llm(
                extracted_text, 
                image_uris, 
                field_requests,
                additional_instructions
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to parse fields: {str(e)}")
        
        # Validate required fields
        errors = []
        for field in field_requests:
            if field.required and (field.name not in extracted_data or extracted_data[field.name] is None):
                errors.append(f"Required field '{field.name}' not found or is null")
        
        response = ParseResponse(
            success=len(errors) == 0,
            extracted_data=extracted_data,
            raw_text=extracted_text if include_raw_text else None,
            errors=errors if errors else None
        )
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "Document Parsing API"}

@app.get("/")
async def root():
    """API information"""
    return {
        "service": "Modular Document Parsing API",
        "version": "1.0.0",
        "description": "Extract specific fields from PDF and image documents",
        "endpoints": {
            "POST /parse": "Parse document and extract specified fields",
            "GET /health": "Health check",
            "GET /docs": "API documentation"
        }
    }

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Document Parsing API with CORS enabled...")
    print("📚 API Documentation: http://localhost:8000/docs")
    print("🔧 Health Check: http://localhost:8000/health")
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)