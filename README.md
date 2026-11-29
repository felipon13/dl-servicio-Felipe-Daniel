# Del Modelo al Servicio: Clasificación de Residuos (TIEL26)

Prototipo de servicio de inferencia basado en Deep Learning para clasificar imágenes de residuos sólidos en tres categorías operativas (**orgánicos**, **inorgánicos** y **reciclables**), desarrollado para la asignatura **Machine Learning (TIEL26)** en INACAP.

**Equipo de trabajo:**
- Felipe [Apellido]
- Daniel [Apellido]

---

## 1. Descripción del Problema y Requisitos

El objetivo es llevar un modelo de visión por computador desde el entrenamiento hasta un servicio de inferencia listo para producción, cumpliendo con las restricciones técnicas del cliente:

- **Latencia:** tiempo de respuesta inferior a **300 ms** por petición en CPU.
- **Recursos:** ejecución en hardware modesto (**CPU, ≤ 4 GB RAM**).
- **Calidad y MLOps:** validación automatizada de código, endpoints y calidad mínima del modelo mediante Integración Continua (**GitHub Actions**) antes de publicar cambios.

---

## 2. Estructura del Repositorio

```text
dl-servicio-Felipe-Daniel/
├── .github/workflows/ci.yml      # Pipeline de CI (lint, pytest, calidad del modelo, build Docker)
├── app/main.py                   # API REST con FastAPI (/health y /predict)
├── model/                        # Modelo optimizado (.tflite) y class_names.json
├── notebooks/01_baseline.ipynb   # Entrenamiento y evaluación del modelo baseline (Google Colab)
├── scripts/benchmark.py          # Medición de latencia p50/p95, throughput y RAM
├── tests/
│   ├── test_api.py               # Pruebas unitarias de los endpoints
│   └── test_model_quality.py     # Validación de umbral mínimo de exactitud
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## 3. Dataset y Modelo Baseline (Hito 1)

- **Dataset:** 8.009 imágenes RGB divididas en `DataTrain` (6.484), `Dataval` (803) y `DataPru` (722). Se unificó la subcategoría `papel` dentro de `reciclables` para conformar 3 clases (`inorganicos`, `organicos` y `reciclables`), aplicando `class_weight` para compensar el desbalanceo. *(El dataset completo se excluye del repositorio por tamaño y se respalda externamente en Google Drive).*
- **Arquitectura:** Transfer Learning con **MobileNetV2** preentrenado en ImageNet (TensorFlow/Keras, entrada `224x224`, normalización `[-1, 1]`).
- **Reproducibilidad:** El código completo, las curvas de entrenamiento y la matriz de confusión se encuentran ejecutados en [`notebooks/01_baseline.ipynb`](notebooks/01_baseline.ipynb).

### Métricas del Baseline (CPU Google Colab, 100 peticiones)

| Métrica | Resultado Baseline | Estado frente al requisito |
| :--- | :---: | :--- |
| **Exactitud en Validación (`Dataval`)** | 89,54% (F1-macro: 0,8945) | Cumple |
| **Exactitud en Prueba (`DataPru`)** | 91,55% (F1-macro: 0,9139) | Cumple |
| **Tamaño del artefacto (`.keras`)** | 9,22 MB | Base para cuantización INT8 |
| **Latencia p50 (1 petición)** | 245,72 ms | Cumple con margen ajustado |
| **Latencia p95 (1 petición)** | **330,69 ms** | **Incumple (< 300 ms) — Requiere optimización** |
| **Throughput** | 3,80 req/s | Referencia base |
| **RAM en inferencia** | 2819,26 MB | Cumple (≤ 4 GB), optimizable con TFLite |

---

## 4. Optimización y Servicio de Inferencia (Semana 2 — En desarrollo)

Para reducir la latencia p95 por debajo de 300 ms y disminuir el consumo de RAM, el modelo baseline será convertido a **TensorFlow Lite (TFLite)** con cuantización post-entrenamiento (**INT8**) y expuesto mediante **FastAPI** dentro de un contenedor **Docker**.

### Ejecución en Modo Local (Docker)

*(Instrucciones preparadas para la entrega final una vez integrados `Dockerfile` y `app/main.py`)*

```bash
# 1. Construir la imagen Docker
docker build -t dl-servicio-residuos .

# 2. Ejecutar el contenedor exponiendo el puerto 8000
docker run -d -p 8000:8000 --name api-residuos dl-servicio-residuos

# 3. Verificar el estado del servicio
curl http://localhost:8000/health
```

### Ejemplo de Consulta a `/predict`

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@imagen_prueba.jpg"
```

---

## 5. Integración Continua (GitHub Actions)

Cada `push` o `pull request` a la rama `main` ejecutará automáticamente el flujo definido en `.github/workflows/ci.yml`:

1. **Linting** de código Python (`ruff` / `flake8`).
2. **Pruebas unitarias** de la API (`pytest tests/test_api.py` sobre `/health` y `/predict`).
3. **Prueba de calidad del modelo** (`pytest tests/test_model_quality.py`, verificando umbral mínimo ≥ 85%).
4. **Construcción de imagen Docker** (`docker build`).

---

## 6. Seguridad y Declaración

- El repositorio no almacena credenciales, llaves privadas (`.pem`, `.env`) ni datasets completos (protegido mediante `.gitignore`).
- Proyecto académico desarrollado para la asignatura Machine Learning (TIEL26) — INACAP.