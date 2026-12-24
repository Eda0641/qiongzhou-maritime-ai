# Stage 1: Build Nova Astro static frontend
FROM node:22-slim AS web-builder
WORKDIR /build/web_nova
ENV ASTRO_TELEMETRY_DISABLED=1
COPY web_nova/package.json web_nova/package-lock.json ./
RUN npm ci
COPY web_nova/ ./
RUN npm run build

# Stage 2: Python + Starlette/Uvicorn + YOLOv8n inference server
FROM python:3.11-slim
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    YOLO_CONFIG_DIR=/app/.ultralytics

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY weights/ ./weights/
COPY demo_samples/ ./demo_samples/
COPY web_dimension/server.py ./web_dimension/server.py
COPY web_nova/server.py ./web_nova/server.py
COPY --from=web-builder /build/web_nova/dist ./web_nova/dist

EXPOSE 7860
CMD ["python", "web_nova/server.py", "--no-browser"]
