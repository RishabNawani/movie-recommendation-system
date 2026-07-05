# Use Python 3.9 slim base image
FROM python:3.9-slim

# Set working directory inside the container
WORKDIR /app

# Install system dependencies (needed for compilation of some libraries if any)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file first to utilize Docker build cache
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files into the container
COPY . .

# Run the training pipeline to generate the model artifacts
RUN python training/train.py --input data/tmdb_5000_movies.csv --output models

# Expose the application port (Render/Hugging Face will map this automatically)
EXPOSE 8000

# Set environment variable for Production Port
ENV PORT=8000

# Start the Flask application using Gunicorn for production
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "app:app"]
