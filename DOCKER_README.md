# Document Parser API - Docker Setup

This directory contains Docker configuration for the Document Parser API.

## Prerequisites

1. **Get Mistral API Key**: Sign up at [Mistral Console](https://console.mistral.ai/) and get your API key
2. **Docker**: Make sure Docker and Docker Compose are installed

## Initial Setup

1. **Copy environment template**:
   ```bash
   cp .env.example .env
   ```

2. **Add your API key**:
   Edit `.env` file and replace `your_mistral_api_key_here` with your actual Mistral API key:
   ```bash
   MISTRAL_API_KEY=your_actual_api_key_here
   ```

## Quick Start

### Development Mode (Default)

```bash
# Build and start the API
./start.sh

# Or manually
docker-compose up --build
```

The API will be available at:
- **API**: <http://localhost:8000>
- **API Documentation**: <http://localhost:8000/docs>
- **Health Check**: <http://localhost:8000/health>

### Production Mode (with Nginx)

```bash
# Start with nginx reverse proxy
./start.sh prod
```

In production mode:
- **API via Nginx**: <http://localhost:80>
- **Direct API**: <http://localhost:8000>
- **API Documentation**: <http://localhost/docs>

## Available Endpoints

- `POST /analyze-fields` - Analyze document and suggest extractable fields
- `POST /quick-parse` - Quick parse using suggested configurations  
- `POST /parse` - Parse document with auto-chunking and cost tracking
- `POST /qna` - Ask questions about document
- `POST /estimate-cost` - Estimate processing costs
- `GET /field-templates` - Get common field templates
- `GET /pricing` - Get current API pricing
- `GET /health` - Health check

## Configuration

## Configuration

### Environment Variables

The application uses the following environment variables:

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `MISTRAL_API_KEY` | ✅ Yes | - | Your Mistral AI API key |
| `LOG_LEVEL` | No | `info` | Application log level (debug, info, warning, error) |
| `MAX_FILE_SIZE` | No | `100MB` | Maximum file upload size |

**Setting Environment Variables:**

1. **Using .env file (Recommended)**:
   ```bash
   cp .env.example .env
   # Edit .env file with your values
   ```

2. **Using docker-compose.yml**:
   ```yaml
   environment:
     - MISTRAL_API_KEY=your_api_key_here
     - LOG_LEVEL=debug
   ```

3. **Using command line**:
   ```bash
   MISTRAL_API_KEY=your_key docker-compose up
   ```

### File Upload Limits
- Default maximum file size: 100MB
- Supported formats: PDF, PNG, JPG, JPEG, GIF, BMP

## Development

### Hot Reload
The default setup includes volume mounting for hot reload during development:
```yaml
volumes:
  - .:/app  # Your code changes will be reflected immediately
```

### Logs
View logs in real-time:
```bash
# All services
docker-compose logs -f

# Just the API
docker-compose logs -f document-parser-api
```

## Stopping Services

```bash
# Stop all services
docker-compose down

# Stop and remove volumes
docker-compose down -v

# Stop production services
docker-compose --profile production down
```

## Testing the API

### Using curl
```bash
# Health check
curl http://localhost:8000/health

# Analyze a document
curl -X POST "http://localhost:8000/analyze-fields" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_document.pdf"

# Quick parse
curl -X POST "http://localhost:8000/quick-parse" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_document.pdf" \
  -F "configuration=auto_detect"
```

### Using the Swagger UI
Visit http://localhost:8000/docs for an interactive API documentation and testing interface.

## Troubleshooting

### Common Issues

1. **Port already in use**
   ```bash
   # Change ports in docker-compose.yml
   ports:
     - "8001:8000"  # Use port 8001 instead
   ```

2. **Out of memory**
   ```bash
   # Add memory limits
   deploy:
     resources:
       limits:
         memory: 2G
   ```

3. **Permission issues**
   ```bash
   # Fix file permissions
   sudo chown -R $USER:$USER .
   ```

### Health Check
The container includes a health check that verifies the API is responding:
```bash
# Check container health
docker-compose ps
```

## Production Considerations

1. **API Key Security**: Store the Mistral API key securely using Docker secrets or environment files
2. **Resource Limits**: Set appropriate CPU and memory limits
3. **Logging**: Configure proper log rotation and centralized logging
4. **Monitoring**: Add monitoring for API performance and costs
5. **SSL/TLS**: Configure HTTPS in production using Let's Encrypt or similar

## File Structure
```
.
├── Dockerfile                 # API container definition
├── docker-compose.yml        # Service orchestration
├── nginx.conf                # Nginx configuration (production)
├── .dockerignore             # Files to ignore during build
├── requirements.txt          # Python dependencies
├── ocr_helper_online.py      # Main API application
└── DOCKER_README.md          # This file
```
