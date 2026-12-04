# Imagen liviana del servicio de inferencia (CPU, sin TensorFlow completo)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=model/model_fp16.tflite \
    MAX_UPLOAD_MB=5 \
    NUM_THREADS=2

WORKDIR /srv

# 1) Dependencias primero (aprovecha la cache de Docker)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) Codigo y modelo optimizado
COPY app/ app/
COPY model/model_fp16.tflite model/

# 3) Usuario sin privilegios (buena practica de seguridad)
RUN useradd --create-home appuser && mkdir -p logs && chown -R appuser /srv
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
