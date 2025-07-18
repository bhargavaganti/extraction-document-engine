# modular_parsing_api.py - Generic document parsing with auto-chunking
import base64
import json
import os
import fitz  # PyMuPDF for PDF processing
from typing import List, Dict, Any, Optional, Union
from fastapi import FastAPI, File, UploadFile, HTTPException, Form, BackgroundTasks, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from pydantic import BaseModel, Field
from mistralai import Mistral, ImageURLChunk, TextChunk
from PIL import Image
import io
import time
from datetime import datetime
import asyncio
import math
import re
import logging
from concurrent.futures import ThreadPoolExecutor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('ocr_extraction.log')
    ]
)
logger = logging.getLogger(__name__)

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

# Timeout settings
DEFAULT_TIMEOUT = 1800  # 30 minutes default timeout (for large documents)
MAX_TIMEOUT = 3600      # 60 minutes max timeout

class ProgressTracker:
    """Track progress for long-running operations"""
    def __init__(self, total_steps: int = 0):
        self.total_steps = total_steps
        self.current_step = 0
        self.start_time = time.time()
        self.last_update = time.time()
        self.status = "initializing"
        self.current_operation = ""
        self.errors = []
    
    def update(self, step: int = None, status: str = None, operation: str = None):
        """Update progress"""
        if step is not None:
            self.current_step = step
        if status is not None:
            self.status = status
        if operation is not None:
            self.current_operation = operation
        self.last_update = time.time()
    
    def add_error(self, error: str):
        """Add error to tracking"""
        self.errors.append({
            "error": error,
            "timestamp": datetime.now().isoformat()
        })
    
    def get_progress(self) -> Dict[str, Any]:
        """Get current progress"""
        elapsed = time.time() - self.start_time
        if self.total_steps > 0:
            progress_percent = (self.current_step / self.total_steps) * 100
        else:
            progress_percent = 0
        
        return {
            "current_step": self.current_step,
            "total_steps": self.total_steps,
            "progress_percent": round(progress_percent, 1),
            "status": self.status,
            "current_operation": self.current_operation,
            "elapsed_time": round(elapsed, 1),
            "errors": self.errors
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

# Note: TimeoutMiddleware removed to allow long-running requests
# Client-side timeouts (e.g., Postman) should be configured separately
# Server-side timeouts are handled per-endpoint with timeout parameters

# Initialize Mistral client with API key from environment
# MISTRAL_API_KEY = os.getenv('MISTRAL_API_KEY')
MISTRAL_API_KEY='iVboG4OjUcTJljKE9NaXnwiltkoOxwcx'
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
        
        response = await asyncio.to_thread(
            lambda: client.chat.complete(
                model="pixtral-12b-latest",
                messages=messages,
                temperature=0,
                max_tokens=50
            )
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
    additional_instructions: str = None,
    progress_tracker: ProgressTracker = None,
    timeout_seconds: int = DEFAULT_TIMEOUT
) -> List[Dict[str, Any]]:
    """Extract line items in chunks and combine results with timeout handling"""
    
    start_time = time.time()
    logger.info(f"🚀 Starting chunked extraction for field: {field.name}")
    logger.info(f"📊 Parameters: chunk_size={field.chunk_size or 50}, total_expected={field.total_expected}, timeout={timeout_seconds}s")
    
    chunk_size = field.chunk_size or 50
    total_expected = field.total_expected
    
    # Auto-detect total if not provided
    if not total_expected:
        logger.info(f"🔍 Auto-detecting total for field: {field.name}")
        print(f"Total not provided for {field.name}, attempting auto-detection...")
        if progress_tracker:
            progress_tracker.update(status="detecting_total", operation=f"Auto-detecting total for {field.name}")
        
        try:
            # Add timeout to total detection
            total_expected = await asyncio.wait_for(
                detect_total_items(extracted_text, image_uris, field, additional_instructions),
                timeout=min(30, timeout_seconds // 4)  # Use 1/4 of total timeout for detection
            )
            
            if total_expected:
                logger.info(f"✅ Auto-detected {total_expected} items for field: {field.name}")
            else:
                logger.warning(f"⚠️ Auto-detection failed for field: {field.name}, using adaptive chunking")
                
        except asyncio.TimeoutError:
            logger.warning(f"⏰ Auto-detection timed out for field: {field.name}")
            print("⚠️ Auto-detection timed out, using adaptive chunking")
            if progress_tracker:
                progress_tracker.add_error("Total detection timed out")
        except Exception as e:
            logger.error(f"❌ Auto-detection failed for field: {field.name}, error: {e}")
            print(f"⚠️ Auto-detection failed: {e}")
            if progress_tracker:
                progress_tracker.add_error(f"Total detection failed: {e}")
        
        if total_expected:
            print(f"✅ Auto-detected {total_expected} items")
        else:
            print("⚠️ Auto-detection failed, using adaptive chunking")
    else:
        logger.info(f"✅ Using provided total: {total_expected} items for field: {field.name}")
        print(f"✅ Using provided total: {total_expected} items")
    
    print(f"Starting chunked extraction for {field.name}")
    print(f"Chunk size: {chunk_size}, Expected total: {total_expected or 'Unknown (adaptive)'}")
    
    all_items = []
    chunk_num = 1
    
    # Determine number of chunks
    if total_expected:
        num_chunks = math.ceil(total_expected / chunk_size)
        logger.info(f"📦 Will process {num_chunks} chunks for {total_expected} items")
        print(f"Will process {num_chunks} chunks")
        
        # Add buffer chunks in case auto-detection was slightly off
        if not field.total_expected:  # Only if auto-detected
            buffer_chunks = max(3, math.ceil(num_chunks * 0.25))  # 25% buffer or minimum 3 chunks
            num_chunks += buffer_chunks
            logger.info(f"🔄 Added {buffer_chunks} buffer chunks for auto-detected total (total: {num_chunks})")
            print(f"Added {buffer_chunks} buffer chunks for auto-detected total (total: {num_chunks})")
    else:
        # Fallback: Auto-detect mode - keep going until no more items
        num_chunks = 50  # Increased safety limit for large documents
        logger.info(f"🔄 Using adaptive mode with {num_chunks} chunk limit")
        print("Using adaptive mode with increased safety limit")
    
    # Update progress tracker
    if progress_tracker:
        progress_tracker.total_steps = num_chunks
        progress_tracker.update(status="extracting_chunks", operation=f"Processing {num_chunks} chunks")
    
    consecutive_empty_chunks = 0
    consecutive_errors = 0
    successful_chunks = 0
    
    logger.info(f"🔄 Starting chunk processing loop for field: {field.name}")
    
    for chunk_idx in range(num_chunks):
        # Check timeout
        elapsed = time.time() - start_time
        if elapsed > timeout_seconds:
            logger.warning(f"⏰ Timeout reached ({timeout_seconds}s) for field: {field.name}, stopping at chunk {chunk_num}")
            print(f"⚠️ Timeout reached ({timeout_seconds}s), stopping at chunk {chunk_num}")
            if progress_tracker:
                progress_tracker.add_error(f"Timeout reached at chunk {chunk_num}")
            break
        
        start_idx = chunk_idx * chunk_size + 1
        end_idx = min((chunk_idx + 1) * chunk_size, total_expected or (chunk_idx + 1) * chunk_size)
        
        logger.info(f"🔄 Processing chunk {chunk_num}/{num_chunks}: items {start_idx}-{end_idx} (field: {field.name})")
        print(f"Processing chunk {chunk_num}: items {start_idx} to {end_idx}")
        
        if progress_tracker:
            progress_tracker.update(
                step=chunk_num,
                operation=f"Processing chunk {chunk_num}: items {start_idx} to {end_idx}"
            )
        
        # Create more robust chunk prompt
        chunk_prompt = f"""
Extract data from this document for the specified range.

FIELD: {field.name}
DESCRIPTION: {field.description or 'Extract items from document'}
DATA TYPE: {field.data_type}

EXTRACTION RULES:
1. Look for items with sequence numbers {start_idx} through {end_idx}
2. Extract ALL items in this range, even if numbering has gaps or inconsistencies
3. Return as JSON array containing objects
4. Each object should have these fields: {field.line_item_fields}
5. If no items found in this range, return empty array []
6. Return ONLY the JSON array, no explanations or comments
7. Include items even if they don't have explicit sequence numbers but fall within the expected range
8. Look for table rows, invoice lines, product entries, or any structured data in this range
9. Be comprehensive - extract everything that matches the field description
10. Don't skip items due to formatting differences or missing data

IMPORTANT: 
- Extract ALL items in the range {start_idx} to {end_idx}
- Don't skip items due to formatting differences
- Be thorough and extract everything that matches the field description
- If an item has some fields missing, still include it with null values
- Continue processing even if some items seem incomplete

{f"ADDITIONAL CONTEXT: {additional_instructions}" if additional_instructions else ""}
"""
        
        try:
            logger.debug(f"📤 Sending API request for chunk {chunk_num} (field: {field.name})")
            messages = [{
                "role": "user",
                "content": [
                    ImageURLChunk(image_url=image_uris[0]) if image_uris else None,
                    TextChunk(text=f"<DOCUMENT_TEXT>\n{extracted_text}\n</DOCUMENT_TEXT>\n\n{chunk_prompt}")
                ]
            }]
            
            messages[0]["content"] = [chunk for chunk in messages[0]["content"] if chunk is not None]
            
            # Add timeout to individual chunk processing
            remaining_time = timeout_seconds - elapsed
            chunk_timeout = min(300, remaining_time // 2)  # Max 5 minutes per chunk, or half remaining time
            
            logger.debug(f"⏱️ Chunk {chunk_num} timeout: {chunk_timeout}s (remaining: {remaining_time}s)")
            
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    lambda: client.chat.complete(
                        model="pixtral-12b-latest",
                        messages=messages,
                        temperature=0,
                        max_tokens=8000  # Increased token limit for larger chunks
                    )
                ),
                timeout=chunk_timeout
            )
            
            # Track token usage for this chunk
            token_tracker.add_chat_usage(response, f"chunk_{chunk_num}")
            
            response_text = clean_json_response(response.choices[0].message.content.strip())
            logger.debug(f"📥 Received response for chunk {chunk_num}: {len(response_text)} chars")
            
            # Parse JSON response
            try:
                chunk_items = json.loads(response_text)
                if isinstance(chunk_items, list):
                    logger.info(f"✅ Chunk {chunk_num}: extracted {len(chunk_items)} items (total so far: {len(all_items) + len(chunk_items)})")
                    print(f"Chunk {chunk_num}: extracted {len(chunk_items)} items")
                    all_items.extend(chunk_items)
                    successful_chunks += 1
                    
                    if len(chunk_items) == 0:
                        consecutive_empty_chunks += 1
                        logger.warning(f"⚠️ Chunk {chunk_num}: empty chunk (consecutive: {consecutive_empty_chunks})")
                        print(f"Chunk {chunk_num}: empty chunk (consecutive: {consecutive_empty_chunks})")
                        
                        # Only stop if we have a known total and we're well past it, or many consecutive empty chunks
                        if total_expected and len(all_items) >= total_expected * 1.1:  # 10% buffer
                            logger.info(f"🎯 Reached expected total of {total_expected} items (with 10% buffer), stopping")
                            print(f"Reached expected total of {total_expected} items (with 10% buffer), stopping")
                            break
                        elif consecutive_empty_chunks >= 10:  # Increased threshold for more robustness
                            logger.info(f"🛑 Stopping extraction after {consecutive_empty_chunks} consecutive empty chunks")
                            print(f"Stopping extraction after {consecutive_empty_chunks} consecutive empty chunks")
                            break
                    else:
                        consecutive_empty_chunks = 0  # Reset counter when we get items
                        consecutive_errors = 0  # Reset error counter on success
                        logger.debug(f"🔄 Chunk {chunk_num}: Reset consecutive counters (got {len(chunk_items)} items)")
                        
                else:
                    logger.error(f"❌ Chunk {chunk_num}: unexpected response format - {type(chunk_items)}")
                    print(f"Chunk {chunk_num}: unexpected response format")
                    consecutive_errors += 1
                    if progress_tracker:
                        progress_tracker.add_error(f"Chunk {chunk_num}: unexpected response format")
                    
            except json.JSONDecodeError as e:
                logger.error(f"❌ Chunk {chunk_num}: JSON parse error - {e}")
                logger.debug(f"📄 Raw response: {response_text[:300]}...")
                print(f"Chunk {chunk_num}: JSON parse error - {e}")
                print(f"Raw response: {response_text[:300]}...")  # Show first 300 chars for debugging
                consecutive_errors += 1
                if progress_tracker:
                    progress_tracker.add_error(f"Chunk {chunk_num}: JSON parse error - {e}")
                
        except asyncio.TimeoutError:
            logger.warning(f"⏰ Chunk {chunk_num}: processing timed out (will continue with next chunk)")
            print(f"Chunk {chunk_num}: processing timed out (will continue with next chunk)")
            consecutive_errors += 1
            if progress_tracker:
                progress_tracker.add_error(f"Chunk {chunk_num}: processing timed out")
            
            # For timeouts, reduce the chunk timeout for subsequent chunks to avoid repeated timeouts
            if chunk_timeout > 120:  # If timeout is more than 2 minutes, reduce it
                chunk_timeout = max(60, chunk_timeout * 0.7)  # Reduce by 30% but keep minimum 60s
                logger.info(f"🔧 Reducing chunk timeout to {chunk_timeout}s for subsequent chunks")
                print(f"Reducing chunk timeout to {chunk_timeout}s for subsequent chunks")
        except Exception as e:
            logger.error(f"❌ Chunk {chunk_num}: extraction error - {e}")
            print(f"Chunk {chunk_num}: extraction error - {e}")
            consecutive_errors += 1
            if progress_tracker:
                progress_tracker.add_error(f"Chunk {chunk_num}: extraction error - {e}")
            
        chunk_num += 1
        
        # Add adaptive delay - longer delay after errors, especially timeouts
        if consecutive_errors > 0:
            delay = min(2.0, 0.5 * consecutive_errors)  # Scale delay with consecutive errors, max 2 seconds
            logger.debug(f"⏱️ Adding {delay}s delay after {consecutive_errors} consecutive errors")
            await asyncio.sleep(delay)
        else:
            # Add smaller delay to avoid rate limiting
            await asyncio.sleep(0.1)
        
        # Log current progress
        logger.debug(f"📊 Progress: {len(all_items)} items, {successful_chunks} successful chunks, "
                    f"{consecutive_empty_chunks} consecutive empty, {consecutive_errors} consecutive errors")
        
        # Enhanced safety breaks - be more tolerant of errors
        if consecutive_errors >= 8:  # Increased error tolerance further
            logger.warning(f"🛑 Stopping after {consecutive_errors} consecutive errors")
            print(f"Stopping after {consecutive_errors} consecutive errors")
            break
            
        # If we have a known total and we've exceeded it significantly, stop
        if total_expected and len(all_items) > total_expected * 1.15:  # 15% buffer
            logger.info(f"🎯 Extracted {len(all_items)} items, exceeds expected {total_expected} by 15%. Stopping.")
            print(f"Extracted {len(all_items)} items, which exceeds expected {total_expected} by 15%. Stopping.")
            break
            
        # For adaptive mode, be more lenient but still have limits
        if not total_expected and consecutive_empty_chunks >= 10:  # Even more lenient for adaptive mode
            logger.info(f"🔄 Adaptive mode: stopping after {consecutive_empty_chunks} consecutive empty chunks")
            print(f"Adaptive mode: stopping after {consecutive_empty_chunks} consecutive empty chunks")
            break
    
    if progress_tracker:
        progress_tracker.update(
            step=progress_tracker.total_steps,
            status="completed",
            operation=f"Extraction complete: {len(all_items)} items"
        )
    
    # Final extraction summary with detailed logging
    total_time = time.time() - start_time
    logger.info(f"🏁 Chunked extraction complete for field: {field.name}")
    logger.info(f"📊 Final Results:")
    logger.info(f"   - Total items extracted: {len(all_items)}")
    logger.info(f"   - Expected total: {total_expected or 'Unknown'}")
    logger.info(f"   - Successful chunks: {successful_chunks}")
    logger.info(f"   - Chunks processed: {chunk_num - 1}")
    logger.info(f"   - Consecutive empty chunks: {consecutive_empty_chunks}")
    logger.info(f"   - Consecutive errors: {consecutive_errors}")
    logger.info(f"   - Total processing time: {total_time:.2f}s")
    logger.info(f"   - Average time per chunk: {total_time/(chunk_num-1):.2f}s" if chunk_num > 1 else "   - Average time per chunk: N/A")
    
    # Log efficiency metrics
    if total_expected:
        efficiency = (len(all_items) / total_expected) * 100 if total_expected > 0 else 0
        logger.info(f"   - Extraction efficiency: {efficiency:.1f}% ({len(all_items)}/{total_expected})")
    
    print(f"Chunked extraction complete:")
    print(f"  - Total items extracted: {len(all_items)}")
    print(f"  - Expected total: {total_expected or 'Unknown'}")
    print(f"  - Successful chunks: {successful_chunks}")
    print(f"  - Chunks processed: {chunk_num - 1}")
    print(f"  - Consecutive empty chunks: {consecutive_empty_chunks}")
    print(f"  - Consecutive errors: {consecutive_errors}")
    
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
        
        response = await asyncio.to_thread(
            lambda: client.chat.complete(
                model="pixtral-12b-latest",
                messages=messages,
                temperature=0,
                max_tokens=2000
            )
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
    additional_instructions: str = None,
    timeout_seconds: int = DEFAULT_TIMEOUT
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Parse all fields from document with automatic chunking for line items"""
    
    start_time = time.time()
    logger.info(f"🚀 Starting parse_all_fields with {len(fields)} fields, timeout: {timeout_seconds}s")
    
    progress_tracker = ProgressTracker(total_steps=len(fields))
    
    extracted_data = {}
    processing_info = {
        "total_fields": len(fields),
        "line_item_fields": 0,
        "single_fields": 0,
        "chunked_fields": [],
        "auto_detected_totals": {},
        "user_provided_totals": {},
        "timeout_seconds": timeout_seconds,
        "processing_started": datetime.now().isoformat()
    }
    
    field_num = 0
    for field in fields:
        field_num += 1
        elapsed = time.time() - start_time
        
        logger.info(f"📝 Processing field {field_num}/{len(fields)}: {field.name} (type: {'line_items' if field.is_line_items else 'single'})")
        
        # Check overall timeout
        if elapsed > timeout_seconds:
            logger.warning(f"⏰ Overall timeout reached ({timeout_seconds}s), stopping at field {field_num}")
            print(f"⚠️ Overall timeout reached ({timeout_seconds}s), stopping at field {field_num}")
            processing_info["timeout_reached"] = True
            processing_info["completed_fields"] = field_num - 1
            break
        
        print(f"Processing field {field_num}/{len(fields)}: {field.name}")
        progress_tracker.update(
            step=field_num,
            status="processing_field",
            operation=f"Processing field: {field.name}"
        )
        
        try:
            remaining_time = timeout_seconds - elapsed
            field_timeout = min(remaining_time * 0.8, 300)  # Use 80% of remaining time, max 5 minutes per field
            
            logger.debug(f"⏱️ Field {field.name} timeout: {field_timeout}s (remaining: {remaining_time}s)")
            
            if field.is_line_items:
                processing_info["line_item_fields"] += 1
                
                # Check if chunking is needed
                if field.chunk_size or field.total_expected:
                    logger.info(f"📦 Using chunked extraction for {field.name} (chunk_size: {field.chunk_size}, total_expected: {field.total_expected})")
                    print(f"Using chunked extraction for {field.name}")
                    processing_info["chunked_fields"].append(field.name)
                    
                    # Track if total was provided vs auto-detected
                    if field.total_expected:
                        processing_info["user_provided_totals"][field.name] = field.total_expected
                    
                    extracted_items = await asyncio.wait_for(
                        extract_line_items_chunked(
                            extracted_text, image_uris, field, additional_instructions,
                            progress_tracker, field_timeout
                        ),
                        timeout=field_timeout
                    )
                    extracted_data[field.name] = extracted_items
                    
                    logger.info(f"✅ Chunked extraction for {field.name} completed: {len(extracted_items) if extracted_items else 0} items")
                    
                    # Record auto-detected total if applicable
                    if not field.total_expected and extracted_items:
                        processing_info["auto_detected_totals"][field.name] = len(extracted_items)
                else:
                    logger.info(f"📝 Using single extraction for line items field: {field.name}")
                    # Single extraction for line items
                    extracted_data[field.name] = await asyncio.wait_for(
                        extract_single_field(
                            extracted_text, image_uris, field, additional_instructions
                        ),
                        timeout=min(field_timeout, 60)  # Max 1 minute for single field
                    )
            else:
                processing_info["single_fields"] += 1
                logger.debug(f"📝 Processing single field: {field.name}")
                extracted_data[field.name] = await asyncio.wait_for(
                    extract_single_field(
                        extracted_text, image_uris, field, additional_instructions
                    ),
                    timeout=min(field_timeout, 60)  # Max 1 minute for single field
                )
                
        except asyncio.TimeoutError:
            logger.error(f"⏰ Field {field.name} timed out")
            print(f"Field {field.name} timed out")
            extracted_data[field.name] = None
            progress_tracker.add_error(f"Field {field.name} timed out")
        except Exception as e:
            logger.error(f"❌ Error processing field {field.name}: {e}")
            print(f"Error processing field {field.name}: {e}")
            extracted_data[field.name] = None
            progress_tracker.add_error(f"Field {field.name} error: {e}")
            
        # Small delay between fields
        await asyncio.sleep(0.1)
    
    progress_tracker.update(
        step=len(fields),
        status="completed",
        operation="All fields processed"
    )
    
    total_processing_time = time.time() - start_time
    logger.info(f"🏁 parse_all_fields completed in {total_processing_time:.2f}s")
    logger.info(f"📊 Processing summary: {processing_info['single_fields']} single fields, {processing_info['line_item_fields']} line item fields")
    
    processing_info["progress"] = progress_tracker.get_progress()
    processing_info["processing_completed"] = datetime.now().isoformat()
    processing_info["total_processing_time"] = total_processing_time
    
    return extracted_data, processing_info

# ── API Endpoints ──────────────────────────────────────────────────────
@app.post("/parse", response_model=ParseResponse)
async def parse_document(
    file: UploadFile = File(...),
    fields: str = Form(...),
    additional_instructions: Optional[str] = Form(None),
    include_raw_text: bool = Form(False),
    include_usage_details: bool = Form(True),
    timeout_seconds: int = Form(DEFAULT_TIMEOUT)
):
    """Parse document with automatic chunking and cost tracking"""
    
    request_start_time = time.time()
    logger.info(f"🚀 Starting parse_document request - timeout: {timeout_seconds}s")
    
    # Validate timeout
    if timeout_seconds > MAX_TIMEOUT:
        raise HTTPException(status_code=400, detail=f"Timeout cannot exceed {MAX_TIMEOUT} seconds")
    
    # Set minimum timeout for large jobs
    if timeout_seconds < 60:
        timeout_seconds = 60
        logger.warning(f"⚠️ Minimum timeout set to 60 seconds for reliable processing")
        print(f"⚠️ Minimum timeout set to 60 seconds for reliable processing")
    
    # Reset token tracker for this request
    token_tracker.reset()
    
    try:
        # Parse fields
        try:
            fields_data = json.loads(fields)
            field_requests = [FieldRequest(**field) for field in fields_data]
            logger.info(f"📋 Parsed {len(field_requests)} field requests")
            
            # Log field details
            line_item_fields = [f for f in field_requests if f.is_line_items]
            single_fields = [f for f in field_requests if not f.is_line_items]
            logger.info(f"📝 Fields breakdown: {len(single_fields)} single fields, {len(line_item_fields)} line item fields")
            
            for field in line_item_fields:
                logger.debug(f"📦 Line item field: {field.name} (chunk_size: {field.chunk_size}, total_expected: {field.total_expected})")
                
        except Exception as e:
            logger.error(f"❌ Invalid fields JSON: {e}")
            raise HTTPException(status_code=400, detail=f"Invalid fields JSON: {str(e)}")
        
        # Read file
        file_bytes = await file.read()
        logger.info(f"📄 File read: {len(file_bytes)} bytes, filename: {file.filename}")
        
        # Extract text with timeout
        try:
            logger.info(f"🔍 Starting OCR extraction for {file.filename}")
            extracted_text, image_uris = await asyncio.wait_for(
                extract_text_from_document(file_bytes, file.filename),
                timeout=min(120, timeout_seconds // 4)  # Max 2 minutes or 1/4 of total timeout for OCR
            )
            logger.info(f"✅ OCR completed: {len(extracted_text)} chars, {len(image_uris)} images")
        except asyncio.TimeoutError:
            logger.error(f"⏰ Document OCR processing timed out")
            raise HTTPException(status_code=408, detail="Document OCR processing timed out")
        except Exception as e:
            logger.error(f"❌ Failed to process document: {e}")
            raise HTTPException(status_code=400, detail=f"Failed to process document: {str(e)}")
        
        # Parse all fields with timeout
        try:
            logger.info(f"🔄 Starting field parsing with {len(field_requests)} fields")
            extracted_data, processing_info = await asyncio.wait_for(
                parse_all_fields(
                    extracted_text, image_uris, field_requests, additional_instructions, timeout_seconds
                ),
                timeout=timeout_seconds
            )
            logger.info(f"✅ Field parsing completed successfully")
        except asyncio.TimeoutError:
            logger.error(f"⏰ Processing timed out after {timeout_seconds}s")
            # Return partial results if timeout occurs
            return ParseResponse(
                success=False,
                extracted_data={},
                processing_info={
                    "error": "Processing timed out",
                    "timeout_seconds": timeout_seconds,
                    "suggestion": "Try reducing the number of fields, using smaller chunks, or increasing the timeout"
                },
                usage_info=token_tracker.get_summary() if include_usage_details else None,
                errors=[f"Processing timed out after {timeout_seconds} seconds"]
            )
        except Exception as e:
            logger.error(f"❌ Failed to parse fields: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to parse fields: {str(e)}")
        
        # Validate required fields
        errors = []
        for field in field_requests:
            if field.required and (field.name not in extracted_data or extracted_data[field.name] is None):
                errors.append(f"Required field '{field.name}' not found or is null")
                logger.warning(f"❌ Required field missing: {field.name}")
        
        # Get usage summary
        usage_summary = token_tracker.get_summary() if include_usage_details else None
        
        # Add raw text if requested
        if include_raw_text:
            processing_info["raw_text"] = extracted_text
        
        # Add processing recommendations
        processing_info["recommendations"] = []
        processing_info["timeout_info"] = {
            "server_timeout": timeout_seconds,
            "client_timeout_note": "If using Postman or similar client, increase client timeout to match server timeout",
            "recommended_client_timeout": timeout_seconds + 60  # Add 1 minute buffer
        }
        
        if processing_info.get("total_processing_time", 0) > timeout_seconds * 0.8:
            processing_info["recommendations"].append("Consider increasing timeout for more reliable processing")
            logger.info(f"💡 Recommendation: Consider increasing timeout (used {processing_info.get('total_processing_time', 0):.1f}s of {timeout_seconds}s)")
        
        line_item_count = sum(len(v) if isinstance(v, list) else 0 for v in extracted_data.values())
        if line_item_count > 500:
            processing_info["recommendations"].append("Large dataset detected - consider using smaller chunk sizes")
            logger.info(f"💡 Recommendation: Large dataset detected ({line_item_count} items) - consider smaller chunks")
        
        # Final request summary
        total_request_time = time.time() - request_start_time
        logger.info(f"🏁 Request completed in {total_request_time:.2f}s")
        logger.info(f"📊 Final summary: {len(errors)} errors, {line_item_count} total line items extracted")
        logger.info(f"✅ Success: {len(errors) == 0}")
        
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
        logger.error(f"❌ Unexpected error in parse_document: {e}")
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

@app.post("/parse-async")
async def parse_document_async(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    fields: str = Form(...),
    additional_instructions: Optional[str] = Form(None),
    timeout_seconds: int = Form(DEFAULT_TIMEOUT)
):
    """Start document parsing as a background task"""
    
    # Generate a unique task ID
    task_id = f"parse_{int(time.time() * 1000)}"
    
    # Store task info (in production, use Redis or database)
    task_info = {
        "task_id": task_id,
        "status": "queued",
        "created_at": datetime.now().isoformat(),
        "timeout_seconds": timeout_seconds
    }
    
    # Add to background tasks
    background_tasks.add_task(
        process_document_background,
        task_id,
        await file.read(),
        file.filename,
        fields,
        additional_instructions,
        timeout_seconds
    )
    
    return {
        "task_id": task_id,
        "status": "queued",
        "message": "Document parsing started in background",
        "check_status_url": f"/task-status/{task_id}"
    }

async def process_document_background(
    task_id: str,
    file_bytes: bytes,
    filename: str,
    fields: str,
    additional_instructions: Optional[str],
    timeout_seconds: int
):
    """Background task for document processing"""
    
    # In production, store this in Redis/database
    print(f"Starting background processing for task {task_id}")
    
    try:
        # Reset token tracker for this request
        token_tracker.reset()
        
        # Parse fields
        fields_data = json.loads(fields)
        field_requests = [FieldRequest(**field) for field in fields_data]
        
        # Extract text
        extracted_text, image_uris = await extract_text_from_document(file_bytes, filename)
        
        # Parse all fields
        extracted_data, processing_info = await parse_all_fields(
            extracted_text, image_uris, field_requests, additional_instructions, timeout_seconds
        )
        
        # Store results (in production, use Redis or database)
        print(f"Background processing completed for task {task_id}")
        
    except Exception as e:
        print(f"Background processing failed for task {task_id}: {e}")

@app.get("/task-status/{task_id}")
async def get_task_status(task_id: str):
    """Get status of background parsing task"""
    
    # In production, retrieve from Redis/database
    return {
        "task_id": task_id,
        "status": "processing",
        "message": "Background task processing is not fully implemented. Use /parse endpoint with timeout instead."
    }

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
            "PDF and image support",
            "Timeout handling",
            "Progress tracking"
        ],
        "endpoints": {
            "POST /analyze-fields": "Analyze document and suggest extractable fields",
            "POST /quick-parse": "Quick parse using suggested configurations",
            "GET /field-templates": "Get common field templates for document types",
            "POST /parse": "Parse document with auto-chunking and timeout (default 2min)",
            "POST /parse-async": "Start document parsing as background task",
            "GET /task-status/{task_id}": "Check status of background parsing task",
            "POST /qna": "Ask questions about document with usage tracking",
            "POST /estimate-cost": "Estimate processing costs before running",
            "GET /pricing": "Get current API pricing information",
            "GET /health": "Health check"
        },
        "timeouts": {
            "default_timeout": f"{DEFAULT_TIMEOUT}s",
            "max_timeout": f"{MAX_TIMEOUT}s",
            "recommendation": "Use timeout_seconds parameter to control processing time"
        }
    }

if __name__ == "__main__":
    try:
        import uvicorn
        print("🚀 Starting Generic Document Parsing API...")
        uvicorn.run(
            "ocr_helper_online:app",  # Use import string for reload to work
            host="0.0.0.0",
            port=8000,
            reload=True,
            timeout_keep_alive=1800,  # 30 minutes keep alive
            timeout_graceful_shutdown=60,
            limit_concurrency=10,
            limit_max_requests=1000,
            backlog=2048,
            access_log=True
        )
    except ImportError:
        print("❌ uvicorn not installed. Install with: pip install uvicorn")
        print("Or run with: python -m uvicorn ocr_helper_online:app --host 0.0.0.0 --port 8000 --reload")