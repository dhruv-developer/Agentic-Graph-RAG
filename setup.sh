#!/bin/bash

# Agentic GraphRAG Setup Script
# This script sets up the development environment for Agentic GraphRAG

set -e

echo "🚀 Setting up Agentic GraphRAG..."

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Python 3.9+ is installed
check_python() {
    print_status "Checking Python version..."
    if command -v python3 &> /dev/null; then
        PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
        REQUIRED_VERSION="3.9"
        if [ "$(printf '%s\n' "$REQUIRED_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" = "$REQUIRED_VERSION" ]; then
            print_success "Python $PYTHON_VERSION is installed"
        else
            print_error "Python 3.9+ is required. Found: $PYTHON_VERSION"
            exit 1
        fi
    else
        print_error "Python 3 is not installed"
        exit 1
    fi
}

# Check if Docker is installed
check_docker() {
    print_status "Checking Docker installation..."
    if command -v docker &> /dev/null; then
        print_success "Docker is installed"
    else
        print_error "Docker is not installed. Please install Docker first."
        exit 1
    fi
    
    if command -v docker-compose &> /dev/null; then
        print_success "Docker Compose is installed"
    else
        print_error "Docker Compose is not installed. Please install Docker Compose first."
        exit 1
    fi
}

# Create virtual environment
setup_venv() {
    print_status "Setting up Python virtual environment..."
    if [ ! -d "venv" ]; then
        python3 -m venv venv
        print_success "Virtual environment created"
    else
        print_warning "Virtual environment already exists"
    fi
    
    source venv/bin/activate
    print_success "Virtual environment activated"
}

# Install Python dependencies
install_dependencies() {
    print_status "Installing Python dependencies..."
    pip install --upgrade pip
    pip install -r requirements.txt
    
    # Install development dependencies
    pip install pytest pytest-asyncio pytest-cov black flake8 mypy safety bandit
    
    print_success "Python dependencies installed"
}

# Setup environment file
setup_env() {
    print_status "Setting up environment configuration..."
    if [ ! -f ".env" ]; then
        cp config.example.env .env 2>/dev/null || cat > .env << EOF
# FastAPI Configuration
FASTAPI_HOST=0.0.0.0
FASTAPI_PORT=8000

# MongoDB Configuration
MONGO_URI=mongodb://localhost:27017
MONGO_DB=agentic_graphrag

# Neo4j Configuration
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password

# Redis Configuration
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_PASSWORD=

# Qdrant Configuration
QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_API_KEY=

# LLM API Keys (REQUIRED - Add your keys here)
ANTHROPIC_API_KEY=your_anthropic_api_key_here
GROQ_API_KEY=your_groq_api_key_here
OPENAI_API_KEY=your_openai_api_key_here

# AWS Configuration (for Neptune)
AWS_ACCESS_KEY_ID=your_aws_access_key_here
AWS_SECRET_ACCESS_KEY=your_aws_secret_key_here
AWS_REGION=us-east-1
NEPTUNE_ENDPOINT=your_neptune_endpoint_here

# Embedding Configuration
EMBEDDING_MODEL=all-MiniLM-L6-v2
EMBEDDING_DIMENSION=384

# Graph Database Configuration
GRAPH_DB_TYPE=neo4j
EOF
        print_success "Environment file created"
        print_warning "Please edit .env file and add your API keys"
    else
        print_warning "Environment file already exists"
    fi
}

# Start services with Docker Compose
start_services() {
    print_status "Starting services with Docker Compose..."
    
    # Check if services are already running
    if docker-compose ps | grep -q "Up"; then
        print_warning "Some services are already running"
        read -p "Do you want to restart all services? (y/N): " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            docker-compose down
            docker-compose up -d
        fi
    else
        docker-compose up -d
    fi
    
    print_success "Services started"
}

# Wait for services to be ready
wait_for_services() {
    print_status "Waiting for services to be ready..."
    
    # Wait for Neo4j
    print_status "Waiting for Neo4j..."
    timeout 60 bash -c 'until curl -f http://localhost:7474 >/dev/null 2>&1; do sleep 2; done' || {
        print_error "Neo4j failed to start"
        exit 1
    }
    
    # Wait for MongoDB
    print_status "Waiting for MongoDB..."
    timeout 60 bash -c 'until docker-compose exec -T mongodb mongosh --eval "db.runCommand({ping: 1})" >/dev/null 2>&1; do sleep 2; done' || {
        print_error "MongoDB failed to start"
        exit 1
    }
    
    # Wait for Redis
    print_status "Waiting for Redis..."
    timeout 60 bash -c 'until docker-compose exec -T redis redis-cli ping >/dev/null 2>&1; do sleep 2; done' || {
        print_error "Redis failed to start"
        exit 1
    }
    
    # Wait for Qdrant
    print_status "Waiting for Qdrant..."
    timeout 60 bash -c 'until curl -f http://localhost:6333/health >/dev/null 2>&1; do sleep 2; done' || {
        print_error "Qdrant failed to start"
        exit 1
    }
    
    print_success "All services are ready"
}

# Run initial tests
run_tests() {
    print_status "Running initial tests..."
    
    # Check if API keys are configured
    if grep -q "your_.*_api_key_here" .env; then
        print_warning "API keys not configured. Skipping tests that require LLM access."
        pytest tests/test_services.py -v -k "not llm" || true
    else
        pytest tests/test_services.py -v || true
    fi
    
    print_success "Tests completed"
}

# Display setup completion information
show_completion_info() {
    echo
    print_success "🎉 Agentic GraphRAG setup completed!"
    echo
    echo "📋 Next steps:"
    echo "1. Edit .env file and add your API keys:"
    echo "   - GROQ_API_KEY (required for LLM features)"
    echo "   - OPENAI_API_KEY (optional, for OpenAI models)"
    echo "   - ANTHROPIC_API_KEY (optional, for Claude models)"
    echo
    echo "2. Activate the virtual environment:"
    echo "   source venv/bin/activate"
    echo
    echo "3. Start the application:"
    echo "   uvicorn app.main:app --reload"
    echo
    echo "4. Access the application:"
    echo "   - API: http://localhost:8000"
    echo "   - API Docs: http://localhost:8000/docs"
    echo "   - Neo4j Browser: http://localhost:3000"
    echo "   - MongoDB Express: http://localhost:8081"
    echo "   - Redis Commander: http://localhost:8082"
    echo
    echo "🧪 Run tests:"
    echo "   pytest tests/ -v"
    echo
    echo "📚 Read the documentation:"
    echo "   cat README.md"
    echo
}

# Main setup function
main() {
    echo "🔧 Agentic GraphRAG Development Environment Setup"
    echo "=================================================="
    echo
    
    check_python
    check_docker
    setup_venv
    install_dependencies
    setup_env
    start_services
    wait_for_services
    run_tests
    show_completion_info
}

# Handle script arguments
case "${1:-}" in
    --help|-h)
        echo "Usage: $0 [OPTIONS]"
        echo
        echo "Options:"
        echo "  --help, -h     Show this help message"
        echo "  --services     Only start Docker services"
        echo "  --test         Only run tests"
        echo "  --clean        Clean up and start fresh"
        echo
        exit 0
        ;;
    --services)
        start_services
        wait_for_services
        ;;
    --test)
        source venv/bin/activate 2>/dev/null || {
            print_error "Virtual environment not found. Run setup first."
            exit 1
        }
        run_tests
        ;;
    --clean)
        print_status "Cleaning up..."
        docker-compose down -v
        rm -rf venv
        rm -f .env
        print_success "Cleanup completed"
        main
        ;;
    *)
        main
        ;;
esac
