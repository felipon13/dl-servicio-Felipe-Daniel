"""Benchmark reproducible: exactitud, F1-macro, tamano, latencia p50/p95, throughput y RAM.

Cada modelo se mide en un PROCESO NUEVO para que la RAM sea comparable
(el .tflite se ejecuta con ai-edge-litert, sin cargar TensorFlow completo).

Uso (Colab, entorno de ejecucion CPU):
    !python scripts/benchmark.py --model model/baseline_mobilenetv2.keras --data /content/drive/MyDrive/dataset/DataPru --preproc raw
    !python scripts/benchmark.py --model model/model_int8.tflite        --data /content/drive/MyDrive/dataset/DataPru --preproc raw
"""
import argparse
import json
import os
import pathlib
import platform
import time

import numpy as np
import psutil
from PIL import Image

T0 = time.perf_counter()
CLASSES = ["inorganicos", "organicos", "reciclables"]
ALIAS = {"papel": "reciclables"}  # papel se fusiono en reciclables
IMG_SIZE = 224
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def preprocess(path, mode):
    arr = np.asarray(Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32)
    if mode == "mobilenet":
        arr = arr / 127.5 - 1.0
    return arr[None, ...]


def list_dataset(root):
    items = []
    for d in sorted(pathlib.Path(root).iterdir()):
        if not d.is_dir():
            continue
        name = ALIAS.get(d.name.lower(), d.name.lower())
        if name not in CLASSES:
            continue
        items += [(p, CLASSES.index(name)) for p in d.rglob("*") if p.suffix.lower() in EXTS]
    return items


def load_predictor(path, threads):
    if path.endswith(".keras"):
        import tensorflow as tf
        model = tf.keras.models.load_model(path)
        return lambda x: model(x, training=False).numpy()[0]

    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite import Interpreter  # ultimo recurso (carga TF completo)
    itp = Interpreter(model_path=path, num_threads=threads)
    itp.allocate_tensors()
    inp, out = itp.get_input_details()[0], itp.get_output_details()[0]

    def predict(x):
        if inp["dtype"] in (np.int8, np.uint8):
            s, z = inp["quantization"]
            x = np.clip(np.round(x / s + z), np.iinfo(inp["dtype"]).min, np.iinfo(inp["dtype"]).max)
        itp.set_tensor(inp["index"], x.astype(inp["dtype"]))
        itp.invoke()
        y = itp.get_tensor(out["index"])[0]
        if out["dtype"] in (np.int8, np.uint8):
            s, z = out["quantization"]
            y = (y.astype(np.float32) - z) * s
        return y

    return predict


def f1_macro(y_true, y_pred, k):
    f1s = []
    for c in range(k):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="carpeta DataPru con subcarpetas por clase")
    ap.add_argument("--preproc", choices=["raw", "mobilenet"], default="raw")
    ap.add_argument("--n", type=int, default=100, help="peticiones para medir latencia")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    proc = psutil.Process(os.getpid())
    predict = load_predictor(args.model, args.threads)
    data = list_dataset(args.data)
    if not data:
        raise SystemExit("No se encontraron imagenes: revisa --data y los nombres de carpetas")

    # Arranque en frio: inicio del proceso -> primera prediccion
    predict(preprocess(data[0][0], args.preproc))
    cold_ms = (time.perf_counter() - T0) * 1000

    # 1) Calidad sobre todo el conjunto de prueba
    y_true, y_pred = [], []
    for p, y in data:
        y_true.append(y)
        y_pred.append(int(np.argmax(predict(preprocess(p, args.preproc)))))
    y_true, y_pred = np.array(y_true), np.array(y_pred)

    # 2) Latencia: n peticiones individuales (imagen ya decodificada)
    rng = np.random.default_rng(0)
    sample = [preprocess(data[i][0], args.preproc) for i in rng.integers(0, len(data), args.n)]
    for x in sample[:10]:
        predict(x)  # calentamiento
    lat, rss = [], []
    t_start = time.perf_counter()
    for x in sample:
        t = time.perf_counter()
        predict(x)
        lat.append((time.perf_counter() - t) * 1000)
        rss.append(proc.memory_info().rss)
    total_s = time.perf_counter() - t_start

    res = {
        "modelo": pathlib.Path(args.model).name,
        "accuracy": float(np.mean(y_true == y_pred)),
        "f1_macro": f1_macro(y_true, y_pred, len(CLASSES)),
        "n_test": int(len(y_true)),
        "size_mb": os.path.getsize(args.model) / 1024 / 1024,
        "p50_ms": float(np.percentile(lat, 50)),
        "p95_ms": float(np.percentile(lat, 95)),
        "throughput_rps": args.n / total_s,
        "ram_mb": max(rss) / 1024 / 1024,
        "cold_start_ms": cold_ms,
        "hardware": f"{platform.processor() or platform.machine()} · {psutil.cpu_count()} vCPU · "
                    f"{psutil.virtual_memory().total / 1024**3:.1f} GB RAM · threads={args.threads}",
    }
    pathlib.Path(args.out).mkdir(exist_ok=True)
    out_file = pathlib.Path(args.out) / (pathlib.Path(args.model).stem + ".json")
    out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
