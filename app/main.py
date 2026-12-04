"""Servicio de inferencia: clasificacion de residuos (inorganicos / organicos / reciclables).

Ejecutar local:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
Docs interactivas: http://localhost:8000/docs
"""
import io
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # alternativas si ai-edge-litert no esta instalado
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite import Interpreter

# ---------------- Configuracion (por variables de entorno) ----------------
MODEL_PATH = os.getenv("MODEL_PATH", "model/model_fp16.tflite")
CLASSES = os.getenv("CLASSES", "inorganicos,organicos,reciclables").split(",")
MAX_BYTES = int(os.getenv("MAX_UPLOAD_MB", "5")) * 1024 * 1024
NUM_THREADS = int(os.getenv("NUM_THREADS", "2"))
IMG_SIZE = 224
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
LOG_FILE = os.getenv("LOG_FILE", "logs/requests.log")

# ---------------- Log de cada peticion con su tiempo de respuesta ----------------
Path(LOG_FILE).parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_FILE, encoding="utf-8")],
)
log = logging.getLogger("dl-servicio")


class TFLiteModel:
    """Envuelve el interprete TFLite. El interprete no es thread-safe: se protege con un lock."""

    def __init__(self, path: str, threads: int):
        self.path = path
        self.itp = Interpreter(model_path=path, num_threads=threads)
        self.itp.allocate_tensors()
        self.inp = self.itp.get_input_details()[0]
        self.out = self.itp.get_output_details()[0]
        self.lock = threading.Lock()

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.inp["dtype"] in (np.int8, np.uint8):  # por si se sirve el modelo INT8 puro
            s, z = self.inp["quantization"]
            x = np.clip(np.round(x / s + z), np.iinfo(self.inp["dtype"]).min, np.iinfo(self.inp["dtype"]).max)
        with self.lock:
            self.itp.set_tensor(self.inp["index"], x.astype(self.inp["dtype"]))
            self.itp.invoke()
            y = self.itp.get_tensor(self.out["index"])[0]
        if self.out["dtype"] in (np.int8, np.uint8):
            s, z = self.out["quantization"]
            y = (y.astype(np.float32) - z) * s
        return y


state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    t = time.perf_counter()
    state["model"] = TFLiteModel(MODEL_PATH, NUM_THREADS)
    state["started"] = time.time()
    log.info("Modelo cargado: %s en %.1f ms", MODEL_PATH, (time.perf_counter() - t) * 1000)
    yield
    state.clear()


app = FastAPI(
    title="Clasificador de residuos – TIEL26",
    description="MobileNetV2 (transfer learning) optimizado a TFLite FP16. Clases: " + ", ".join(CLASSES),
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    t = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t) * 1000
    response.headers["X-Process-Time-ms"] = f"{ms:.2f}"
    log.info("%s %s -> %d | %.2f ms", request.method, request.url.path, response.status_code, ms)
    return response


def preprocess(raw: bytes) -> np.ndarray:
    """Valida la imagen y la deja en (1, 224, 224, 3) float32 con pixeles 0-255.
    El reescalado a [-1, 1] lo hace la capa 'mobilenet_rescale' dentro del modelo."""
    try:
        img = Image.open(io.BytesIO(raw))
        img.verify()  # detecta archivos corruptos o que no son imagen
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="El archivo no es una imagen valida.")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    return np.asarray(img, dtype=np.float32)[None, ...]


@app.get("/health")
def health():
    model = state.get("model")
    return {
        "status": "ok" if model else "loading",
        "modelo": Path(MODEL_PATH).name,
        "clases": CLASSES,
        "uptime_s": round(time.time() - state.get("started", time.time()), 1),
    }


@app.post("/predict")
def predict(file: UploadFile = File(..., description="Imagen JPG, PNG o WEBP (max. 5 MB)")):
    t0 = time.perf_counter()

    # --- Validacion de entrada ---
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail=f"Tipo no permitido: {file.content_type}. Use JPG, PNG o WEBP.")
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="Archivo vacio.")
    if len(raw) > MAX_BYTES:
        raise HTTPException(status_code=413, detail=f"Archivo supera el maximo de {MAX_BYTES // 1024 // 1024} MB.")

    x = preprocess(raw)

    # --- Inferencia ---
    t1 = time.perf_counter()
    probs = state["model"].predict(x)
    infer_ms = (time.perf_counter() - t1) * 1000

    idx = int(np.argmax(probs))
    total_ms = (time.perf_counter() - t0) * 1000
    log.info("predict | archivo=%s | clase=%s | conf=%.3f | inferencia=%.2f ms | total=%.2f ms",
             file.filename, CLASSES[idx], float(probs[idx]), infer_ms, total_ms)
    return {
        "clase": CLASSES[idx],
        "confianza": round(float(probs[idx]), 4),
        "probabilidades": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)},
        "latencia_inferencia_ms": round(infer_ms, 2),
        "latencia_total_ms": round(total_ms, 2),
    }
