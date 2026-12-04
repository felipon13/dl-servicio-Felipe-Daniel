"""Pruebas unitarias de la API: /health y /predict (casos validos e invalidos)."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import CLASSES, app

SAMPLE = Path(__file__).parent / "sample_data"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # "with" ejecuta el lifespan (carga el modelo)
        yield c


def first_image() -> Path:
    return next(p for p in sorted(SAMPLE.rglob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["clases"] == CLASSES


def test_predict_imagen_valida(client):
    img = first_image()
    with open(img, "rb") as f:
        r = client.post("/predict", files={"file": (img.name, f, "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["clase"] in CLASSES
    assert 0.0 <= body["confianza"] <= 1.0
    assert abs(sum(body["probabilidades"].values()) - 1.0) < 0.01
    assert body["latencia_total_ms"] < 300  # requisito del cliente
    assert "X-Process-Time-ms" in r.headers


def test_predict_rechaza_tipo_no_permitido(client):
    r = client.post("/predict", files={"file": ("nota.txt", b"hola", "text/plain")})
    assert r.status_code == 415


def test_predict_rechaza_archivo_corrupto(client):
    r = client.post("/predict", files={"file": ("falsa.jpg", b"esto no es una imagen", "image/jpeg")})
    assert r.status_code == 400


def test_predict_rechaza_archivo_vacio(client):
    r = client.post("/predict", files={"file": ("vacia.jpg", b"", "image/jpeg")})
    assert r.status_code == 400


def test_predict_rechaza_archivo_grande(client):
    grande = b"\xff" * (6 * 1024 * 1024)  # 6 MB > limite de 5 MB
    r = client.post("/predict", files={"file": ("grande.jpg", grande, "image/jpeg")})
    assert r.status_code == 413


def test_predict_sin_archivo(client):
    r = client.post("/predict")
    assert r.status_code == 422
