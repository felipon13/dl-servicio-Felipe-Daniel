"""Convierte el baseline Keras a TensorFlow Lite en 3 variantes de cuantizacion.

Uso (Colab):
    !python scripts/convert_tflite.py --keras model/baseline_mobilenetv2.keras \
        --rep-data /content/drive/MyDrive/dataset/DataTrain --preproc raw

--preproc raw       -> el modelo YA incluye el reescalado [-1,1] (capa Rescaling dentro del modelo)
--preproc mobilenet -> el reescalado se hacia FUERA del modelo (x/127.5 - 1)
"""
import argparse
import pathlib

import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = 224
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def preprocess(img: Image.Image, mode: str) -> np.ndarray:
    arr = np.asarray(img.convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32)
    if mode == "mobilenet":
        arr = arr / 127.5 - 1.0
    return arr[None, ...]


def representative_dataset(root: str, mode: str, limit: int = 200):
    paths = [p for p in pathlib.Path(root).rglob("*") if p.suffix.lower() in EXTS]
    rng = np.random.default_rng(42)
    rng.shuffle(paths)

    def gen():
        for p in paths[:limit]:
            yield [preprocess(Image.open(p), mode)]

    return gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keras", required=True, help="ruta al .keras del baseline")
    ap.add_argument("--rep-data", required=True, help="carpeta con imagenes (DataTrain) para calibrar INT8")
    ap.add_argument("--preproc", choices=["raw", "mobilenet"], default="raw")
    ap.add_argument("--out", default="model")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = tf.keras.models.load_model(args.keras)
    saved_dir = out / "_saved_model"
    model.export(str(saved_dir))  # SavedModel: camino recomendado con Keras 3

    variants = {
        "model_dynamic.tflite": "dynamic",  # pesos INT8, activaciones float
        "model_fp16.tflite": "fp16",        # pesos FP16
        "model_int8.tflite": "int8",        # pesos + activaciones INT8 (calibrado)
    }
    for fname, kind in variants.items():
        conv = tf.lite.TFLiteConverter.from_saved_model(str(saved_dir))
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        if kind == "fp16":
            conv.target_spec.supported_types = [tf.float16]
        elif kind == "int8":
            conv.representative_dataset = representative_dataset(args.rep_data, args.preproc)
        tfl = conv.convert()
        (out / fname).write_bytes(tfl)
        print(f"{fname}: {len(tfl) / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()
