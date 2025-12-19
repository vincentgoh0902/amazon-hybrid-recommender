# Base Image: Official Python 3.11 Slim (smaller and faster)
FROM python:3.11-slim

# Set working directory inside the container
WORKDIR /app

# Install system dependencies (needed for compiling some Python packages)
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 1. Install CPU-only PyTorch first
# This saves ~2GB of space by not downloading GPU drivers (which you don't need for Docker)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2. Copy requirements file
COPY requirements.txt .

# 3. Install the rest of the dependencies
# We use --no-cache-dir to keep the image small
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy the entire project into the container
COPY . .

# Expose the ports for Backend (8000) and Frontend (8501)
EXPOSE 8000
EXPOSE 8501

# Default command (Docker Compose will actually override this, but it's good practice)
CMD ["python", "-m", "uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]