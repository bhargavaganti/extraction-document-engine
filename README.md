# Generic Document Parsing API

## Overview

The Generic Document Parsing API is designed to facilitate the extraction of structured data from documents such as PDFs and images. It leverages FastAPI for building the API and Mistral OCR for optical character recognition.

## Key Features

- **Automatic Chunking**: Efficiently handles large datasets by breaking them into manageable chunks.
- **Cost Tracking**: Monitors API usage and calculates costs based on token and image processing.
- **Field Extraction**: Supports both single field and line item extraction with customizable configurations.
- **Document QnA**: Allows users to query document content directly.
- **Comprehensive Endpoints**: Provides a range of endpoints for parsing, analysis, and cost estimation.

## API Endpoints

### POST /parse
Parses documents with automatic chunking and cost tracking.
- **Request**: `file` (UploadFile), `fields` (str), `additional_instructions` (Optional[str])
- **Response**: `ParseResponse` model

### POST /qna
Allows asking questions about the document with cost tracking.
- **Request**: `file` (UploadFile), `question` (str), `context` (Optional[str])
- **Response**: JSON with question and answer

### POST /analyze-fields
Analyzes documents and suggests extractable fields.
- **Request**: `file` (UploadFile), `document_type` (Optional[str])
- **Response**: JSON with analysis results

### POST /quick-parse
Performs quick parsing using suggested field configurations.
- **Request**: `file` (UploadFile), `configuration` (str)
- **Response**: JSON with parse results

### GET /field-templates
Provides common field templates for different document types.
- **Response**: JSON with field templates

### POST /estimate-cost
Estimates processing costs without actual processing.
- **Request**: `file` (UploadFile), `fields` (str)
- **Response**: JSON with cost estimation

### GET /pricing
Provides current API pricing information.
- **Response**: JSON with pricing details

### GET /health
Health check endpoint.
- **Response**: JSON with service status

### GET /
Root endpoint providing service information.
- **Response**: JSON with service details

## Setup Instructions

1. **Install Dependencies**: Ensure you have Python and pip installed. Run `pip install -r requirements.txt` to install necessary packages.
2. **Environment Configuration**: Set up any required environment variables in the `.env` file.
3. **Run the API**: Use `uvicorn` to start the API server: `uvicorn ocr_helper_online:app --host 0.0.0.0 --port 8000 --reload`.

## Architectural Decisions

- **FastAPI**: Chosen for its speed and ease of use in building APIs.
- **Mistral OCR**: Utilized for its robust OCR capabilities.
- **Token Tracking**: Implemented to monitor and manage API usage and costs effectively.

## Business Logic

- **Field Extraction**: Supports both single and line item extraction with customizable options.
- **Cost Estimation**: Provides users with an estimate of processing costs before execution.

## Usage Examples

- **Parsing a Document**: Use the `/parse` endpoint to extract fields from a document.
- **Document QnA**: Use the `/qna` endpoint to ask questions about document content.

For more detailed examples and usage, refer to the API documentation.
