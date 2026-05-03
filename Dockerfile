# PulmoScan — Production Dockerfile
FROM python:3.10-slim

LABEL maintainer="Priyambad Kumar Dubey <priyambaddubey2004@gmail.com>"
LABEL description="PulmoScan: End-to-End Pulmonary Disease Detection API"

WORKDIR /app

# System deps for TensorFlow and image processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxrender1 libxext6 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8080

CMD ["python", "app.py"]
