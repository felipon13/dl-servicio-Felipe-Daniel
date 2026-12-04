"""Compuerta de calidad del modelo: el pipeline de CI FALLA si la exactitud
sobre tests/sample_data cae bajo el umbral acordado en el plan (85 %)."""
import os
from pathlib import Path

import numpy as np

from app.main import CLASSES, MODEL_PATH, TFLiteModel, preprocess

SAMPLE = Path(__file__).parent / "sample_data"
MIN_ACCURACY = float(os.getenv("MIN_ACCURACY", "0.85"))
MAX_MODEL_MB = float(os.getenv("MAX_MODEL_MB", "5"))


def load_samples():
    items = []
    for i, c in enumerate(CLASSES):
        items += [(p, i) for p in sorted((SAMPLE / c).glob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    return items


def test_hay_datos_de_prueba_para_cada_clase():
    for c in CLASSES:
        assert any((SAMPLE / c).glob("*")), f"Faltan imagenes de prueba para la clase {c}"


def test_tamano_del_artefacto():
    mb = os.path.getsize(MODEL_PATH) / 1024 / 1024
    assert mb < MAX_MODEL_MB, f"Modelo de {mb:.2f} MB supera el limite de {MAX_MODEL_MB} MB"


def test_exactitud_minima():
    model = TFLiteModel(MODEL_PATH, threads=2)
    samples = load_samples()
    aciertos = sum(int(np.argmax(model.predict(preprocess(p.read_bytes())))) == y for p, y in samples)
    acc = aciertos / len(samples)
    print(f"\nExactitud en sample_data: {acc:.2%} ({aciertos}/{len(samples)}) | umbral {MIN_ACCURACY:.0%}")
    assert acc >= MIN_ACCURACY, f"Exactitud {acc:.2%} bajo el umbral {MIN_ACCURACY:.0%}: se bloquea el despliegue"
