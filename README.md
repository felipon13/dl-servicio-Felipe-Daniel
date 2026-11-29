Del Modelo al Servicio: Clasificación de Residuos (TIEL26)Prototipo de servicio de inferencia basado en Deep Learning para la clasificación automática de imágenes de residuos sólidos en tres categorías operativas (orgánicos, inorgánicos y reciclables), desarrollado para la asignatura Machine Learning (TIEL26) en INACAP.Equipo de TrabajoFelipe [Apellido]Daniel [Apellido]1. Descripción del Problema y RequisitosEl objetivo es llevar un modelo de visión por computador a producción cumpliendo con las siguientes restricciones técnicas del cliente:Latencia: tiempo de respuesta inferior a 300 ms por petición en CPU.Recursos: ejecución en hardware modesto (CPU, ≤ 4 GB RAM).Calidad y MLOps: pruebas automatizadas de código, API y calidad del modelo mediante Integración Continua (GitHub Actions) antes de publicar cambios.2. Estructura del Repositoriodl-servicio-Felipe-Daniel/
├── .github/workflows/ci.yml      # Pipeline de CI (lint, pytest, calidad modelo, build Docker)
├── app/main.py                   # API REST con FastAPI (/health y /predict)
├── model/                        # Modelo optimizado (.tflite) y class_names.json
├── notebooks/01_baseline.ipynb   # Entrenamiento y evaluación del modelo baseline (Colab)
├── scripts/benchmark.py          # Medición de latencia p50/p95, throughput y RAM
├── tests/
│   ├── test_api.py               # Pruebas unitarias de los endpoints
│   └── test_model_quality.py     # Validación de umbral mínimo de exactitud
├── Dockerfile
├── requirements.txt
└── README.md
3. Dataset y Modelo Baseline (Hito 1)Dataset: 8.009 imágenes RGB divididas en DataTrain (6.484), Dataval (803) y DataPru (722). Se unificó la subcategoría papel dentro de reciclables para conformar 3 clases (inorganicos, organicos, reciclables), aplicando class_weight para compensar el desbalanceo.Arquitectura: Transfer Learning con MobileNetV2 preentrenado en ImageNet (TensorFlow/Keras, entrada 224×224).Reproducibilidad: El código completo, curvas de entrenamiento y matriz de confusión están disponibles en notebooks/01_baseline.ipynb.Métricas del Baseline (CPU Google Colab, 100 peticiones)MétricaResultado BaselineEstado frente al requisitoExactitud en Validación (Dataval)89,54% (F1-macro: 0,8945)CumpleExactitud en Prueba (DataPru)91,55% (F1-macro: 0,9139)CumpleTamaño del artefacto (.keras)9,22 MBBase para cuantización INT8Latencia p50 (1 petición)245,72 msCumple con margen ajustadoLatencia p95 (1 petición)330,69 msIncumple (< 300 ms) — Requiere optimizaciónThroughput3,80 req/sReferencia baseRAM en inferencia2819,26 MBCumple (≤ 4 GB), optimizable con TFLite4. Optimización y Servicio de Inferencia (Semana 2 — En desarrollo)Para reducir la latencia p95 por debajo de 300 ms y disminuir el consumo de RAM, el modelo baseline será convertido a TensorFlow Lite (TFLite) con cuantización post-entrenamiento (INT8) y expuesto mediante FastAPI dentro de un contenedor Docker.Ejecución en Modo Local (Docker)(Se habilitará una vez completado el Dockerfile y app/main.py en la Semana 2)# 1. Construir la imagen Docker
docker build -t dl-servicio-residuos .

# 2. Ejecutar el contenedor exponiendo el puerto 8000
docker run -d -p 8000:8000 --name api-residuos dl-servicio-residuos

# 3. Verificar estado del servicio
curl http://localhost:8000/health
Ejemplo de Consulta a /predictcurl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@imagen_prueba.jpg"
5. Integración Continua (GitHub Actions)Cada push o pull request a la rama main ejecutará automáticamente:Linting de código Python (ruff / flake8).Pruebas unitarias de la API (pytest tests/test_api.py).Prueba de calidad del modelo (pytest tests/test_model_quality.py, umbral mínimo ≥ 85%).Construcción de imagen Docker (docker build).6. Licencia y DeclaraciónProyecto académico desarrollado para Machine Learning (TIEL26) — INACAP. El repositorio no almacena credenciales, llaves privadas ni datasets completos (protegido mediante .gitignore).