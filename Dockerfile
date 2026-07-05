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

# Expose port 7860 (Hugging Face Spaces requires port 7860)
EXPOSE 7860

# Set environment variable for port 7860
ENV PORT=7860

# Start the Flask application using Gunicorn on port 7860
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "app:app"]
