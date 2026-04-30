#!/bin/bash
set -e

echo "🚀 Setting up UEIP locally..."

# Check prerequisites
echo "Checking prerequisites..."
python3 --version || (echo "❌ Python 3.11+ required" && exit 1)
docker --version || (echo "❌ Docker required" && exit 1)
docker compose version || (echo "❌ Docker Compose required" && exit 1)

echo "✅ Prerequisites check passed"

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
echo "Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt -r requirements-dev.txt

# Copy env file
echo "Setting up environment configuration..."
if [ ! -f .env ]; then
    cp .env.example .env
    echo "⚠️  Please edit .env and add your API keys before proceeding"
    echo "Required API keys:"
    echo "  - TWITTER_BEARER_TOKEN"
    echo "  - OPENWEATHERMAP_API_KEY"
    echo "  - TOMTOM_API_KEY"
    echo "  - NEWSAPI_KEY"
fi

# Start infrastructure
echo "Starting infrastructure services..."
docker compose up -d postgres redis kafka zookeeper mlflow

# Wait for postgres
echo "⏳ Waiting for PostgreSQL to be ready..."
until docker compose exec postgres pg_isready -U ueip_user; do
    echo "PostgreSQL not ready yet..."
    sleep 2
done
echo "✅ PostgreSQL is ready"

# Run migrations
echo "Running database migrations..."
alembic upgrade head

# Initialize MLflow
echo "Checking MLflow..."
sleep 5

# Initialize Airflow
echo "Initializing Airflow..."
docker compose up -d airflow-webserver airflow-scheduler
sleep 10

# Create Airflow admin user (if not exists)
docker compose exec airflow-webserver airflow db init 2>/dev/null || true
docker compose exec airflow-webserver airflow users create \
    --username admin \
    --password admin \
    --firstname UEIP \
    --lastname Admin \
    --role Admin \
    --email admin@ueip.local \
    2>/dev/null || echo "Admin user already exists"

echo ""
echo "✅ UEIP is ready!"
echo ""
echo "📊 Dashboard:     http://localhost:8501"
echo "🔌 API Docs:      http://localhost:8000/docs"
echo "🧪 MLflow UI:     http://localhost:5000"
echo "✈️  Airflow UI:    http://localhost:8080 (admin/admin)"
echo "📈 Grafana:       http://localhost:3000"
echo ""
echo "To start the Streamlit dashboard:"
echo "  source .venv/bin/activate"
echo "  streamlit run src/dashboard/app.py"
