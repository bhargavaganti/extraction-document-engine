# Introduction
The Modular Document Parsing API is designed to extract specific fields from PDF and image documents. It leverages advanced OCR technology to process documents and return structured data. This API is ideal for applications that require automated data extraction from utility bills, invoices, and other structured documents.

# Getting Started

## Installation Process
1. **Clone the Repository**:
   ```bash
   git clone https://github.com/yourusername/modular-parsing-api.git
   cd modular-parsing-api
   ```

2. **Create a Virtual Environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set Environment Variables**:
   - Ensure you have a valid `MISTRAL_API_KEY` set in your environment.

## Software Dependencies
- Python 3.8+
- FastAPI
- PyMuPDF
- Mistral AI
- Pillow

## API References
- **POST /parse**: Parse a document and extract specified fields.
- **GET /health**: Check the health status of the API.
- **GET /**: Retrieve API information and available endpoints.

# Build and Test

## Running the Application
To start the API server, run:
```bash
uvicorn ocr_helper:app --host 0.0.0.0 --port 8000 --reload
```

## Testing
Currently, there are no automated tests. Manual testing can be performed using tools like Postman or cURL.

# Contribute
We welcome contributions from the community. To contribute:
1. Fork the repository.
2. Create a new branch for your feature or bugfix.
3. Submit a pull request with a clear description of your changes.

# Deployment Guidelines
To deploy the application, ensure all environment variables are set and use a production-ready server like Gunicorn with Uvicorn workers.
