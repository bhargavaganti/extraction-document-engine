# modular_parsing_api.py - Generic document parsing with auto-chunking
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
import time
from datetime import datetime
import asyncio
import math
import re

# Cost tracking constants (Mistral API pricing - update as needed)
PRICING = {
    "pixtral-12b-latest": {
        "input_tokens": 0.00015,   # per 1K tokens
        "output_tokens": 0.00015,  # per 1K tokens
    },
    "mistral-ocr-latest": {
        "per_image": 0.002,  # per image processed
    }
}

class TokenTracker:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_images_processed = 0
        self.api_calls = 0
        self.start_time = time.time()
        self.call_details = []
    
    def add_chat_usage(self, response, operation="chat"):
        """Add usage from chat completion response"""
        if hasattr(response, 'usage') and response.usage:
            input_tokens = getattr(response.usage, 'prompt_tokens', 0)
            output_tokens = getattr(response.usage, 'completion_tokens', 0)
        else:
            # Fallback estimation if usage not available
            input_tokens = 0
            output_tokens = 0
        
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.api_calls += 1
        
        self.call_details.append({
            "operation": operation,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "timestamp": datetime.now().isoformat()
        })
    
    def add_ocr_usage(self, num_images=1):
        """Add usage from OCR processing"""
        self.total_images_processed += num_images
        self.api_calls += 1
        
        self.call_details.append({
            "operation": "ocr",
            "images_processed": num_images,
            "timestamp": datetime.now().isoformat()
        })
    
    def calculate_costs(self):
        """Calculate total costs based on usage"""
        chat_input_cost = (self.total_input_tokens / 1000) * PRICING["pixtral-12b-latest"]["input_tokens"]
        chat_output_cost = (self.total_output_tokens / 1000) * PRICING["pixtral-12b-latest"]["output_tokens"]
        ocr_cost = self.total_images_processed * PRICING["mistral-ocr-latest"]["per_image"]
        
        return {
            "chat_input_cost": round(chat_input_cost, 6),
            "chat_output_cost": round(chat_output_cost, 6),
            "ocr_cost": round(ocr_cost, 6),
            "total_cost": round(chat_input_cost + chat_output_cost + ocr_cost, 6)
        }
    
    def get_summary(self):
        """Get complete usage summary"""
        processing_time = time.time() - self.start_time
        costs = self.calculate_costs()
        
        return {
            "token_usage": {
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "total_tokens": self.total_input_tokens + self.total_output_tokens
            },
            "api_usage": {
                "total_api_calls": self.api_calls,
                "images_processed": self.total_images_processed,
                "processing_time_seconds": round(processing_time, 2)
            },
            "costs": costs,
            "call_details": self.call_details
        }

# Global token tracker
token_tracker = TokenTracker()

app = FastAPI(title="Generic Document Parsing API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Mistral client with API key from environment
MISTRAL_API_KEY = os.getenv('MISTRAL_API_KEY')
if not MISTRAL_API_KEY:
    raise ValueError("MISTRAL_API_KEY environment variable is required")

client = Mistral(api_key=MISTRAL_API_KEY)

# ── Request/Response Models ──────────────────────────────────────────
class FieldRequest(BaseModel):
    name: str = Field(..., description="Field name to extract")
    description: Optional[str] = Field(None, description="Description of what to look for")
    required: bool = Field(True, description="Whether this field is required")
    data_type: str = Field("string", description="Expected data type")
    is_line_items: bool = Field(False, description="Whether this field contains line items")
    line_item_fields: Optional[List[str]] = Field(None, description="Sub-fields for line items")
    chunk_size: Optional[int] = Field(None, description="Items per chunk for large datasets")
    total_expected: Optional[int] = Field(None, description="Total expected number of items")

class ParseResponse(BaseModel):
    success: bool
    extracted_data: Dict[str, Any]
    processing_info: Optional[Dict[str, Any]] = None
    usage_info: Optional[Dict[str, Any]] = None
    errors: Optional[List[str]] = None

# ── Helper Functions ──────────────────────────────────────────────────
def convert_pdf_to_images(pdf_bytes: bytes) -> List[bytes]:
    """Convert PDF pages to images"""
    pdf_document = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []
    
    for page_num in range(pdf_document.page_count):
        page = pdf_document[page_num]
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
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
        images = convert_pdf_to_images(file_bytes)
        for i, img_bytes in enumerate(images):
            uri = encode_image_to_base64(img_bytes, "png")
            image_uris.append(uri)
    elif is_image(file_bytes):
        img_format = filename.split('.')[-1].lower() if '.' in filename else 'jpeg'
        if img_format not in ['png', 'jpg', 'jpeg', 'gif', 'bmp']:
            img_format = 'jpeg'
        uri = encode_image_to_base64(file_bytes, img_format)
        image_uris.append(uri)
    else:
        raise ValueError("Unsupported file format")
    
    # Process each image/page with Mistral OCR
    for uri in image_uris:
        try:
            ocr_result = client.ocr.process(
                document=ImageURLChunk(image_url=uri),
                model="mistral-ocr-latest"
            )
            page_text = ocr_result.pages[0].markdown
            extracted_texts.append(page_text)
            
            # Track OCR usage
            token_tracker.add_ocr_usage(1)
            
        except Exception as e:
            extracted_texts.append(f"[OCR Error: {e}]")
    
    combined_text = "\n\n--- Page Break ---\n\n".join(extracted_texts)
    return combined_text, image_uris

def clean_json_response(response_text: str) -> str:
    """Clean and fix JSON response from LLM"""
    # Remove markdown code blocks
    if response_text.startswith('```json'):
        response_text = response_text[7:]
    elif response_text.startswith('```'):
        response_text = response_text[3:]
    
    if response_text.endswith('```'):
        response_text = response_text[:-3]
    
    response_text = response_text.strip()
    
    # Fix common JSON issues
    response_text = re.sub(r',\s*}', '}', response_text)
    response_text = re.sub(r',\s*]', ']', response_text)
    
    return response_text

async def detect_total_items(
    extracted_text: str,
    image_uris: List[str],
    field: FieldRequest,
    additional_instructions: str = None
) -> int:
    """Detect total number of items in the document using multiple methods"""
    
    # Method 1: Look for explicit totals in text
    text_patterns = [
        r'Total\s+(\d+)',
        r'(\d+)\s+items?',
        r'Items?\s*[:=]\s*(\d+)',
        r'Count\s*[:=]\s*(\d+)',
        r'(\d+)\s+total',
        r'(\d+)\.00\s+0\.00\s+\d+\.\d+',  # Common in invoice totals
    ]
    
    for pattern in text_patterns:
        matches = re.findall(pattern, extracted_text, re.IGNORECASE)
        if matches:
            # Get the largest reasonable number (likely the total)
            numbers = [int(m) if isinstance(m, str) else int(m[0]) if isinstance(m, tuple) else int(m) for m in matches]
            reasonable_totals = [n for n in numbers if 10 <= n <= 1000]  # Reasonable range
            if reasonable_totals:
                detected = max(reasonable_totals)
                print(f"Text pattern detection found: {detected}")
                return detected
    
    # Method 2: Count sequential numbers
    sequential_pattern = r'^\s*(\d+)\s+'
    lines = extracted_text.split('\n')
    sequential_numbers = []
    
    for line in lines:
        match = re.match(sequential_pattern, line.strip())
        if match:
            num = int(match.group(1))
            if 1 <= num <= 1000:  # Reasonable range
                sequential_numbers.append(num)
    
    if sequential_numbers:
        max_sequential = max(sequential_numbers)
        # Check if we have a good sequence (at least 50% coverage)
        expected_sequence = set(range(1, max_sequential + 1))
        actual_sequence = set(sequential_numbers)
        coverage = len(actual_sequence) / len(expected_sequence)
        
        if coverage >= 0.3:  # If we found at least 30% of expected sequence
            print(f"Sequential number detection found: {max_sequential} (coverage: {coverage:.1%})")
            return max_sequential
    
    # Method 3: Use LLM for intelligent detection
    detection_prompt = f"""
Analyze this document to determine the total number of line items, entries, or records.

FIELD: {field.name}
DESCRIPTION: {field.description or 'Count all items/entries in the document'}

ANALYSIS INSTRUCTIONS:
1. Look for numbered sequences (1, 2, 3... up to what number?)
2. Look for table rows with data
3. Look for any mention of "Total", "Count", or similar indicators
4. Look for invoice line items, product entries, or similar structured data
5. Count all individual entries/items/records

IMPORTANT: 
- Return ONLY the final number
- Look for the highest sequential number if items are numbered
- If you see "Total: 164.00" or similar, that's likely a count, not an amount

{f"CONTEXT: {additional_instructions}" if additional_instructions else ""}

Total count:"""
    
    try:
        messages = [{
            "role": "user", 
            "content": [
                ImageURLChunk(image_url=image_uris[0]) if image_uris else None,
                TextChunk(text=f"<DOCUMENT_TEXT>\n{extracted_text}\n</DOCUMENT_TEXT>\n\n{detection_prompt}")
            ]
        }]
        
        messages[0]["content"] = [chunk for chunk in messages[0]["content"] if chunk is not None]
        
        response = client.chat.complete(
            model="pixtral-12b-latest",
            messages=messages,
            temperature=0,
            max_tokens=50
        )
        
        # Track token usage
        token_tracker.add_chat_usage(response, "total_detection")
        
        response_text = response.choices[0].message.content.strip()
        
        # Extract number from response
        numbers = re.findall(r'\d+', response_text)
        if numbers:
            detected_total = int(numbers[0])
            if 10 <= detected_total <= 1000:  # Sanity check
                print(f"LLM detection found: {detected_total}")
                return detected_total
            
    except Exception as e:
        print(f"LLM detection failed: {e}")
    
    print("Could not auto-detect total, will use adaptive chunking")
    return None

async def extract_line_items_chunked(
    extracted_text: str,
    image_uris: List[str],
    field: FieldRequest,
    additional_instructions: str = None
) -> List[Dict[str, Any]]:
    """Extract line items in chunks and combine results"""
    
    chunk_size = field.chunk_size or 50
    total_expected = field.total_expected
    
    # Auto-detect total if not provided
    if not total_expected:
        print(f"Total not provided for {field.name}, attempting auto-detection...")
        total_expected = await detect_total_items(extracted_text, image_uris, field, additional_instructions)
        if total_expected:
            print(f"✅ Auto-detected {total_expected} items")
        else:
            print("⚠️ Auto-detection failed, using adaptive chunking")
    else:
        print(f"✅ Using provided total: {total_expected} items")
    
    print(f"Starting chunked extraction for {field.name}")
    print(f"Chunk size: {chunk_size}, Expected total: {total_expected or 'Unknown (adaptive)'}")
    
    all_items = []
    chunk_num = 1
    
    # Determine number of chunks
    if total_expected:
        num_chunks = math.ceil(total_expected / chunk_size)
        print(f"Will process {num_chunks} chunks")
    else:
        # Fallback: Auto-detect mode - keep going until no more items
        num_chunks = 20  # Safety limit
        print("Using adaptive mode with safety limit")
    
    consecutive_empty_chunks = 0
    
    for chunk_idx in range(num_chunks):
        start_idx = chunk_idx * chunk_size + 1
        end_idx = min((chunk_idx + 1) * chunk_size, total_expected or (chunk_idx + 1) * chunk_size)
        
        print(f"Processing chunk {chunk_num}: items {start_idx} to {end_idx}")
        
        # Create generic chunk prompt
        chunk_prompt = f"""
Extract data from this document.

FIELD: {field.name}
DESCRIPTION: {field.description or 'Extract items from document'}
DATA TYPE: {field.data_type}

EXTRACTION RULES:
1. Extract items with sequence numbers {start_idx} through {end_idx}
2. Return as JSON array containing objects
3. Each object should have these fields: {field.line_item_fields}
4. If no items found in this range, return empty array []
5. Return ONLY the JSON array, no explanations

{f"ADDITIONAL CONTEXT: {additional_instructions}" if additional_instructions else ""}
"""
        
        try:
            messages = [{
                "role": "user",
                "content": [
                    ImageURLChunk(image_url=image_uris[0]) if image_uris else None,
                    TextChunk(text=f"<DOCUMENT_TEXT>\n{extracted_text}\n</DOCUMENT_TEXT>\n\n{chunk_prompt}")
                ]
            }]
            
            messages[0]["content"] = [chunk for chunk in messages[0]["content"] if chunk is not None]
            
            response = client.chat.complete(
                model="pixtral-12b-latest",
                messages=messages,
                temperature=0,
                max_tokens=6000
            )
            
            # Track token usage for this chunk
            token_tracker.add_chat_usage(response, f"chunk_{chunk_num}")
            
            response_text = clean_json_response(response.choices[0].message.content.strip())
            
            # Parse JSON response
            try:
                chunk_items = json.loads(response_text)
                if isinstance(chunk_items, list):
                    print(f"Chunk {chunk_num}: extracted {len(chunk_items)} items")
                    all_items.extend(chunk_items)
                    
                    if len(chunk_items) == 0:
                        consecutive_empty_chunks += 1
                        if consecutive_empty_chunks >= 2:  # Stop after 2 consecutive empty chunks
                            print(f"Stopping extraction after {consecutive_empty_chunks} empty chunks")
                            break
                    else:
                        consecutive_empty_chunks = 0
                        
                else:
                    print(f"Chunk {chunk_num}: unexpected response format")
                    consecutive_empty_chunks += 1
                    
            except json.JSONDecodeError as e:
                print(f"Chunk {chunk_num}: JSON parse error - {e}")
                consecutive_empty_chunks += 1
                
        except Exception as e:
            print(f"Chunk {chunk_num}: extraction error - {e}")
            consecutive_empty_chunks += 1
            
        chunk_num += 1
        
        # Add delay to avoid rate limiting
        await asyncio.sleep(0.3)
        
        # Safety break
        if consecutive_empty_chunks >= 3:
            break
    
    print(f"Chunked extraction complete: {len(all_items)} total items extracted")
    return all_items

async def extract_single_field(
    extracted_text: str,
    image_uris: List[str],
    field: FieldRequest,
    additional_instructions: str = None
) -> Any:
    """Extract a single field from document"""
    
    field_prompt = f"""
Extract the following field from this document:

FIELD NAME: {field.name}
DESCRIPTION: {field.description or 'Extract field value'}
DATA TYPE: {field.data_type}
REQUIRED: {field.required}

RESPONSE FORMAT:
Return ONLY a JSON object with the field name as key and extracted value as value.

{f"ADDITIONAL CONTEXT: {additional_instructions}" if additional_instructions else ""}
"""
    
    try:
        messages = [{
            "role": "user",
            "content": [
                ImageURLChunk(image_url=image_uris[0]) if image_uris else None,
                TextChunk(text=f"<DOCUMENT_TEXT>\n{extracted_text}\n</DOCUMENT_TEXT>\n\n{field_prompt}")
            ]
        }]
        
        messages[0]["content"] = [chunk for chunk in messages[0]["content"] if chunk is not None]
        
        response = client.chat.complete(
            model="pixtral-12b-latest",
            messages=messages,
            temperature=0,
            max_tokens=2000
        )
        
        # Track token usage
        token_tracker.add_chat_usage(response, f"single_field_{field.name}")
        
        response_text = clean_json_response(response.choices[0].message.content.strip())
        
        try:
            result = json.loads(response_text)
            return result.get(field.name) if isinstance(result, dict) else result
        except json.JSONDecodeError:
            return response_text.strip()
            
    except Exception as e:
        print(f"Error extracting field {field.name}: {e}")
        return None

async def parse_all_fields(
    extracted_text: str,
    image_uris: List[str],
    fields: List[FieldRequest],
    additional_instructions: str = None
) -> Dict[str, Any]:
    """Parse all fields from document with automatic chunking for line items"""
    
    extracted_data = {}
    processing_info = {
        "total_fields": len(fields),
        "line_item_fields": 0,
        "single_fields": 0,
        "chunked_fields": [],
        "auto_detected_totals": {},
        "user_provided_totals": {}
    }
    
    for field in fields:
        print(f"Processing field: {field.name}")
        
        try:
            if field.is_line_items:
                processing_info["line_item_fields"] += 1
                
                # Check if chunking is needed
                if field.chunk_size or field.total_expected:
                    print(f"Using chunked extraction for {field.name}")
                    processing_info["chunked_fields"].append(field.name)
                    
                    # Track if total was provided vs auto-detected
                    if field.total_expected:
                        processing_info["user_provided_totals"][field.name] = field.total_expected
                    
                    extracted_items = await extract_line_items_chunked(
                        extracted_text, image_uris, field, additional_instructions
                    )
                    extracted_data[field.name] = extracted_items
                    
                    # Record auto-detected total if applicable
                    if not field.total_expected and extracted_items:
                        processing_info["auto_detected_totals"][field.name] = len(extracted_items)
                else:
                    # Single extraction for line items
                    extracted_data[field.name] = await extract_single_field(
                        extracted_text, image_uris, field, additional_instructions
                    )
            else:
                processing_info["single_fields"] += 1
                extracted_data[field.name] = await extract_single_field(
                    extracted_text, image_uris, field, additional_instructions
                )
                
        except Exception as e:
            print(f"Error processing field {field.name}: {e}")
            extracted_data[field.name] = None
            
        # Small delay between fields
        await asyncio.sleep(0.1)
    
    return extracted_data, processing_info

# ── API Endpoints ──────────────────────────────────────────────────────
@app.post("/parse", response_model=ParseResponse)
async def parse_document(
    file: UploadFile = File(...),
    fields: str = Form(...),
    additional_instructions: Optional[str] = Form(None),
    include_raw_text: bool = Form(False),
    include_usage_details: bool = Form(True)
):
    """Parse document with automatic chunking and cost tracking"""
    
    # Reset token tracker for this request
    token_tracker.reset()
    
    try:
        # Parse fields
        try:
            fields_data = json.loads(fields)
            field_requests = [FieldRequest(**field) for field in fields_data]
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid fields JSON: {str(e)}")
        
        # Read file
        file_bytes = await file.read()
        
        # Extract text
        try:
            extracted_text, image_uris = await extract_text_from_document(file_bytes, file.filename)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to process document: {str(e)}")
        
        # Parse all fields
        try:
            extracted_data, processing_info = await parse_all_fields(
                extracted_text, image_uris, field_requests, additional_instructions
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to parse fields: {str(e)}")
        
        # Validate required fields
        errors = []
        for field in field_requests:
            if field.required and (field.name not in extracted_data or extracted_data[field.name] is None):
                errors.append(f"Required field '{field.name}' not found or is null")
        
        # Get usage summary
        usage_summary = token_tracker.get_summary() if include_usage_details else None
        
        return ParseResponse(
            success=len(errors) == 0,
            extracted_data=extracted_data,
            processing_info=processing_info,
            usage_info=usage_summary,
            errors=errors if errors else None
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")

@app.post("/qna")
async def document_qna(
    file: UploadFile = File(...),
    question: str = Form(...),
    context: Optional[str] = Form(None),
    include_usage_details: bool = Form(True)
):
    """Ask questions about the document with cost tracking"""
    
    # Reset token tracker for QnA
    qna_tracker = TokenTracker()
    
    try:
        file_bytes = await file.read()
        extracted_text, image_uris = await extract_text_from_document(file_bytes, file.filename)
        
        # Track OCR usage
        qna_tracker.add_ocr_usage(len(image_uris))
        
        qna_prompt = f"""
Answer the following question based on the document content:

QUESTION: {question}

{f"ADDITIONAL CONTEXT: {context}" if context else ""}

Provide a clear, direct answer based on the document content.
"""
        
        messages = [{
            "role": "user",
            "content": [
                ImageURLChunk(image_url=image_uris[0]) if image_uris else None,
                TextChunk(text=f"<DOCUMENT_TEXT>\n{extracted_text}\n</DOCUMENT_TEXT>\n\n{qna_prompt}")
            ]
        }]
        
        messages[0]["content"] = [chunk for chunk in messages[0]["content"] if chunk is not None]
        
        response = client.chat.complete(
            model="pixtral-12b-latest",
            messages=messages,
            temperature=0,
            max_tokens=2000
        )
        
        # Track token usage
        qna_tracker.add_chat_usage(response, "qna")
        
        usage_summary = qna_tracker.get_summary() if include_usage_details else None
        
        return {
            "question": question,
            "answer": response.choices[0].message.content.strip(),
            "success": True,
            "usage_info": usage_summary
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"QnA failed: {str(e)}")

@app.post("/analyze-fields")
async def analyze_document_fields(
    file: UploadFile = File(...),
    document_type: Optional[str] = Form(None),
    include_suggestions: bool = Form(True)
):
    """Analyze document and suggest extractable fields"""
    
    try:
        file_bytes = await file.read()
        extracted_text, image_uris = await extract_text_from_document(file_bytes, file.filename)
        
        # Track OCR usage for analysis
        analysis_tracker = TokenTracker()
        analysis_tracker.add_ocr_usage(len(image_uris))
        
        analysis_prompt = f"""
Analyze this document and identify all the fields that can be extracted.

DOCUMENT TYPE: {document_type or 'Unknown - please identify'}

ANALYSIS INSTRUCTIONS:
1. Identify the document type (invoice, receipt, form, etc.)
2. List all extractable fields you can find
3. Identify any tabular data or line items
4. Estimate quantities for line items
5. Suggest appropriate data types for each field

Return a JSON response with this structure:
{{
  "document_type": "identified document type",
  "single_fields": [
    {{
      "name": "field_name",
      "description": "what this field contains",
      "data_type": "string|number|date",
      "sample_value": "example from document",
      "required": true/false
    }}
  ],
  "line_item_fields": [
    {{
      "name": "table_name",
      "description": "description of the table/list",
      "estimated_count": 150,
      "line_item_fields": ["col1", "col2", "col3"],
      "sample_items": [
        {{"col1": "sample", "col2": 123, "col3": "value"}}
      ]
    }}
  ],
  "document_structure": {{
    "total_pages": 5,
    "has_tables": true,
    "has_images": false,
    "complexity": "high|medium|low"
  }}
}}
"""
        
        messages = [{
            "role": "user",
            "content": [
                ImageURLChunk(image_url=image_uris[0]) if image_uris else None,
                TextChunk(text=f"<DOCUMENT_TEXT>\n{extracted_text}\n</DOCUMENT_TEXT>\n\n{analysis_prompt}")
            ]
        }]
        
        messages[0]["content"] = [chunk for chunk in messages[0]["content"] if chunk is not None]
        
        response = client.chat.complete(
            model="pixtral-12b-latest",
            messages=messages,
            temperature=0,
            max_tokens=4000
        )
        
        analysis_tracker.add_chat_usage(response, "field_analysis")
        
        response_text = clean_json_response(response.choices[0].message.content.strip())
        
        try:
            analysis_result = json.loads(response_text)
        except json.JSONDecodeError:
            # Fallback if JSON parsing fails
            analysis_result = {
                "document_type": "Unknown",
                "single_fields": [],
                "line_item_fields": [],
                "document_structure": {"complexity": "unknown"},
                "error": "Could not parse analysis result"
            }
        
        # Generate suggested field configurations if requested
        suggested_configs = None
        if include_suggestions:
            suggested_configs = generate_field_suggestions(analysis_result)
        
        return {
            "analysis": analysis_result,
            "suggested_configurations": suggested_configs,
            "usage_info": analysis_tracker.get_summary(),
            "success": True
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Field analysis failed: {str(e)}")

def generate_field_suggestions(analysis_result: dict) -> dict:
    """Generate ready-to-use field configurations"""
    
    configurations = {}
    
    # Basic configuration - just single fields
    basic_fields = []
    for field in analysis_result.get("single_fields", []):
        basic_fields.append({
            "name": field.get("name"),
            "description": field.get("description"),
            "required": field.get("required", True),
            "data_type": field.get("data_type", "string")
        })
    
    configurations["basic"] = {
        "description": "Extract only single fields (no line items)",
        "estimated_cost": "Low",
        "fields": basic_fields
    }
    
    # Complete configuration - everything
    complete_fields = basic_fields.copy()
    for line_item_field in analysis_result.get("line_item_fields", []):
        chunk_size = min(30, max(10, line_item_field.get("estimated_count", 50) // 5))
        
        complete_fields.append({
            "name": line_item_field.get("name"),
            "description": line_item_field.get("description"),
            "required": True,
            "data_type": "array",
            "is_line_items": True,
            "line_item_fields": line_item_field.get("line_item_fields", []),
            "chunk_size": chunk_size,
            "total_expected": line_item_field.get("estimated_count")
        })
    
    configurations["complete"] = {
        "description": "Extract all fields including line items",
        "estimated_cost": "High",
        "fields": complete_fields
    }
    
    # Auto-detect configuration - no manual totals
    auto_fields = basic_fields.copy()
    for line_item_field in analysis_result.get("line_item_fields", []):
        auto_fields.append({
            "name": line_item_field.get("name"),
            "description": line_item_field.get("description"),
            "required": True,
            "data_type": "array",
            "is_line_items": True,
            "line_item_fields": line_item_field.get("line_item_fields", []),
            "chunk_size": 25
            # No total_expected - will auto-detect
        })
    
    configurations["auto_detect"] = {
        "description": "Auto-detect totals for maximum flexibility",
        "estimated_cost": "Medium-High",
        "fields": auto_fields
    }
    
    return configurations

@app.post("/quick-parse")
async def quick_parse_with_suggestions(
    file: UploadFile = File(...),
    configuration: str = Form("auto_detect"),  # basic, complete, auto_detect
    document_type: Optional[str] = Form(None)
):
    """Quick parse using suggested field configurations"""
    
    try:
        # First analyze the document
        file_bytes = await file.read()
        
        # Reset file position for reuse
        file.file.seek(0)
        
        # Get field suggestions
        analysis_result = await analyze_document_fields(
            file=file, 
            document_type=document_type,
            include_suggestions=True
        )
        
        # Extract the requested configuration
        if configuration not in analysis_result["suggested_configurations"]:
            raise HTTPException(400, f"Invalid configuration. Available: {list(analysis_result['suggested_configurations'].keys())}")
        
        config = analysis_result["suggested_configurations"][configuration]
        fields_json = json.dumps(config["fields"])
        
        # Reset file position again
        file.file.seek(0)
        
        # Parse using the suggested configuration
        parse_result = await parse_document(
            file=file,
            fields=fields_json,
            additional_instructions=f"Document type: {analysis_result['analysis'].get('document_type', 'Unknown')}",
            include_usage_details=True
        )
        
        return {
            "quick_parse_result": parse_result,
            "used_configuration": {
                "name": configuration,
                "description": config["description"],
                "field_count": len(config["fields"])
            },
            "analysis_summary": {
                "document_type": analysis_result["analysis"].get("document_type"),
                "complexity": analysis_result["analysis"].get("document_structure", {}).get("complexity")
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Quick parse failed: {str(e)}")

@app.get("/field-templates")
async def get_field_templates():
    """Get common field templates for different document types"""
    
    templates = {
        "invoice": {
            "description": "Standard invoice fields",
            "fields": [
                {"name": "invoice_number", "description": "Invoice number", "required": True, "data_type": "string"},
                {"name": "invoice_date", "description": "Invoice date", "required": True, "data_type": "string"},
                {"name": "supplier_name", "description": "Supplier company name", "required": True, "data_type": "string"},
                {"name": "supplier_address", "description": "Supplier address", "required": False, "data_type": "string"},
                {"name": "customer_name", "description": "Customer company name", "required": True, "data_type": "string"},
                {"name": "total_amount", "description": "Total invoice amount", "required": True, "data_type": "number"},
                {"name": "tax_amount", "description": "Total tax amount", "required": False, "data_type": "number"},
                {"name": "line_items", "description": "Invoice line items", "required": True, "data_type": "array", 
                 "is_line_items": True, "line_item_fields": ["description", "quantity", "unit_price", "total"], "chunk_size": 25}
            ]
        },
        "receipt": {
            "description": "Standard receipt fields",
            "fields": [
                {"name": "merchant_name", "description": "Store/merchant name", "required": True, "data_type": "string"},
                {"name": "date", "description": "Purchase date", "required": True, "data_type": "string"},
                {"name": "total_amount", "description": "Total amount paid", "required": True, "data_type": "number"},
                {"name": "payment_method", "description": "Payment method used", "required": False, "data_type": "string"},
                {"name": "items", "description": "Purchased items", "required": False, "data_type": "array",
                 "is_line_items": True, "line_item_fields": ["item_name", "quantity", "price"], "chunk_size": 20}
            ]
        },
        "form": {
            "description": "Generic form fields",
            "fields": [
                {"name": "form_title", "description": "Form title/name", "required": False, "data_type": "string"},
                {"name": "form_data", "description": "All form fields and values", "required": True, "data_type": "array",
                 "is_line_items": True, "line_item_fields": ["field_name", "field_value"], "chunk_size": 30}
            ]
        }
    }
    
    return {
        "templates": templates,
        "usage": "Use these templates as starting points for common document types"
    }
async def estimate_processing_cost(
    file: UploadFile = File(...),
    fields: str = Form(...),
    additional_instructions: Optional[str] = Form(None)
):
    """Estimate processing costs without actually processing"""
    
    try:
        # Parse fields to understand complexity
        fields_data = json.loads(fields)
        field_requests = [FieldRequest(**field) for field in fields_data]
        
        # Read file to get basic info
        file_bytes = await file.read()
        
        # Count pages/images
        if is_pdf(file_bytes):
            images = convert_pdf_to_images(file_bytes)
            num_pages = len(images)
        else:
            num_pages = 1
        
        # Estimate based on field complexity
        line_item_fields = [f for f in field_requests if f.is_line_items]
        single_fields = [f for f in field_requests if not f.is_line_items]
        
        estimated_api_calls = len(single_fields) + num_pages  # OCR calls
        
        # Estimate chunking calls
        for field in line_item_fields:
            if field.chunk_size:
                if field.total_expected:
                    # User provided total - more accurate estimate
                    estimated_chunks = math.ceil(field.total_expected / field.chunk_size)
                    estimated_api_calls += estimated_chunks
                else:
                    # Auto-detection needed - add detection call + estimated chunks
                    estimated_total = 100  # Conservative default estimate
                    estimated_chunks = math.ceil(estimated_total / field.chunk_size)
                    estimated_api_calls += estimated_chunks + 1  # +1 for total detection
        
        # Estimate token usage (rough approximation)
        estimated_input_tokens = estimated_api_calls * 2000  # ~2K tokens per call
        estimated_output_tokens = estimated_api_calls * 500   # ~500 tokens output per call
        
        # Calculate estimated costs
        chat_input_cost = (estimated_input_tokens / 1000) * PRICING["pixtral-12b-latest"]["input_tokens"]
        chat_output_cost = (estimated_output_tokens / 1000) * PRICING["pixtral-12b-latest"]["output_tokens"]
        ocr_cost = num_pages * PRICING["mistral-ocr-latest"]["per_image"]
        total_estimated_cost = chat_input_cost + chat_output_cost + ocr_cost
        
        return {
            "estimation": {
                "document_pages": num_pages,
                "total_fields": len(field_requests),
                "line_item_fields": len(line_item_fields),
                "single_fields": len(single_fields),
                "estimated_api_calls": estimated_api_calls,
                "estimated_tokens": {
                    "input": estimated_input_tokens,
                    "output": estimated_output_tokens,
                    "total": estimated_input_tokens + estimated_output_tokens
                },
                "estimated_costs": {
                    "chat_cost": round(chat_input_cost + chat_output_cost, 6),
                    "ocr_cost": round(ocr_cost, 6),
                    "total_cost": round(total_estimated_cost, 6)
                },
                "estimated_processing_time_minutes": round(estimated_api_calls * 2 / 60, 1)  # ~2 sec per call
            },
            "pricing_info": PRICING,
            "disclaimer": "This is an estimate. Actual usage may vary based on document complexity and content."
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Cost estimation failed: {str(e)}")

@app.get("/pricing")
async def get_pricing_info():
    """Get current API pricing information"""
    return {
        "pricing": PRICING,
        "currency": "USD",
        "last_updated": "2024-01-01",
        "notes": {
            "chat_tokens": "Priced per 1,000 tokens",
            "ocr": "Priced per image processed",
            "minimum_charge": "Actual usage may have minimum charges"
        }
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "Generic Document Parsing API"}

@app.get("/")
async def root():
    return {
        "service": "Generic Document Parsing API",
        "version": "2.0.0",
        "features": [
            "Automatic chunking for large datasets",
            "Auto-detection of total items",
            "Comprehensive cost tracking",
            "Token usage monitoring",
            "Generic field extraction",
            "Document QnA",
            "Cost estimation",
            "PDF and image support"
        ],
        "endpoints": {
            "POST /analyze-fields": "Analyze document and suggest extractable fields",
            "POST /quick-parse": "Quick parse using suggested configurations",
            "GET /field-templates": "Get common field templates for document types",
            "POST /parse": "Parse document with auto-chunking and cost tracking",
            "POST /qna": "Ask questions about document with usage tracking",
            "POST /estimate-cost": "Estimate processing costs before running",
            "GET /pricing": "Get current API pricing information",
            "GET /health": "Health check"
        }
    }

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Generic Document Parsing API...")
    uvicorn.run(
    app,
    host="0.0.0.0",
    port=8000,
    reload=True,
    timeout_keep_alive=600  # <- Keep connection alive for 10 minutes
)