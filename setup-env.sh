#!/bin/bash

# Environment Setup Script for Document Parser API

echo "🔧 Setting up environment for Document Parser API..."

# Check if .env already exists
if [ -f .env ]; then
    echo "⚠️  .env file already exists"
    read -p "Do you want to overwrite it? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Setup cancelled"
        exit 0
    fi
fi

# Copy template
if [ ! -f .env.example ]; then
    echo "❌ .env.example not found"
    exit 1
fi

cp .env.example .env
echo "✅ Created .env file from template"

# Prompt for API key
echo ""
echo "📋 You need a Mistral AI API key to use this service"
echo "   Get one at: https://console.mistral.ai/"
echo ""
read -p "Enter your Mistral API key: " -r
echo

if [ -z "$REPLY" ]; then
    echo "❌ No API key provided"
    exit 1
fi

# Update .env file
if [[ "$OSTYPE" == "darwin"* ]]; then
    # macOS
    sed -i '' "s/your_mistral_api_key_here/$REPLY/" .env
else
    # Linux
    sed -i "s/your_mistral_api_key_here/$REPLY/" .env
fi

echo "✅ API key saved to .env file"
echo ""
echo "🚀 Setup complete! You can now run:"
echo "   ./start.sh        # Start in development mode"
echo "   ./start.sh prod   # Start in production mode"
echo ""
echo "📝 Note: Your .env file contains sensitive information"
echo "   Make sure it's not committed to version control"
