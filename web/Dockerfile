FROM python:3.12-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Модели и CSV монтируются с хоста через docker-compose (см. volumes)
COPY web/ ./web/

RUN pip install --no-cache-dir \
    "pandas>=2.0" \
    "numpy>=1.24" \
    "scikit-learn>=1.3" \
    "joblib>=1.3" \
    "tensorflow>=2.15" \
    "opencv-python-headless>=4.8" \
    "fastapi>=0.110" \
    "uvicorn[standard]>=0.27" \
    "python-multipart>=0.0.9"

WORKDIR /app/web

ENV HOST=0.0.0.0
ENV PORT=8765

EXPOSE 8765

CMD ["python", "app.py"]
