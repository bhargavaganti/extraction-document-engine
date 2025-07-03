#!/bin/bash

# Document Parser API - Startup Script

set -e

echo "🚀 Starting Document Parser API..."

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "❌ Docker is not running. Please start Docker first."
    exit 1
fi

# Check for environment file
if [ ! -f .env ]; then
    echo "⚠️  No .env file found. Creating from template..."
    if [ -f .env.example ]; then
        cp .env.example .env
        echo "📝 Please edit .env file and add your MISTRAL_API_KEY"
        echo "   You can get your API key from: https://console.mistral.ai/"
        echo ""
        read -p "Press Enter after you've added your API key to .env file..."
    else
        echo "❌ No .env.example template found"
        exit 1
    fi
fi

# Check if API key is set
if ! grep -q "MISTRAL_API_KEY=your_mistral_api_key_here" .env; then
    echo "✅ API key appears to be configured"
else
    echo "❌ Please set your MISTRAL_API_KEY in the .env file"
    echo "   Edit .env and replace 'your_mistral_api_key_here' with your actual API key"
    exit 1
fi

# Default mode
MODE=${1:-dev}

case $MODE in
    "dev"|"development")
        echo "📝 Starting in Development Mode..."
        echo "   - API will be available at: http://localhost:8000"
        echo "   - Documentation at: http://localhost:8000/docs"
        echo "   - Hot reload enabled for code changes"
        echo ""
        docker-compose up --build
        ;;
        
    "prod"|"production")
        echo "🏭 Starting in Production Mode..."
        echo "   - API will be available at: http://localhost:80"
        echo "   - Direct API access: http://localhost:8000"
        echo "   - Running with Nginx reverse proxy"
        echo ""
        docker-compose --profile production up -d --build
        echo "✅ Services started in background"
        echo "📊 Check status with: docker-compose ps"
        echo "📋 View logs with: docker-compose logs -f"
        ;;
        
    "stop")
        echo "⏹️ Stopping all services..."
        docker-compose down
        docker-compose --profile production down 2>/dev/null || true
        echo "✅ All services stopped"
        ;;
        
    "clean")
        echo "🧹 Cleaning up containers and volumes..."
        docker-compose down -v
        docker-compose --profile production down -v 2>/dev/null || true
        docker system prune -f
        echo "✅ Cleanup complete"
        ;;
        
    "logs")
        echo "📋 Showing logs..."
        docker-compose logs -f
        ;;
        
    "health")
        echo "🏥 Checking service health..."
        if curl -s http://localhost:8000/health > /dev/null; then
            echo "✅ API is healthy"
            curl -s http://localhost:8000/health | python3 -m json.tool
        else
            echo "❌ API is not responding"
            echo "📊 Container status:"
            docker-compose ps
        fi
        ;;
        
    "help"|"-h"|"--help")
        echo "Usage: $0 [MODE]"
        echo ""
        echo "Modes:"
        echo "  dev         Start in development mode (default)"
        echo "  prod        Start in production mode with Nginx"
        echo "  stop        Stop all services"
        echo "  clean       Stop services and clean up containers/volumes"
        echo "  logs        Show service logs"
        echo "  health      Check API health"
        echo "  help        Show this help message"
        echo ""
        echo "Examples:"
        echo "  $0              # Start in development mode"
        echo "  $0 dev          # Start in development mode"
        echo "  $0 prod         # Start in production mode"
        echo "  $0 stop         # Stop all services"
        echo "  $0 logs         # View logs"
        echo "  $0 health       # Check if API is running"
        ;;
        
    *)
        echo "❌ Unknown mode: $MODE"
        echo "Run '$0 help' for usage information"
        exit 1
        ;;
esac
