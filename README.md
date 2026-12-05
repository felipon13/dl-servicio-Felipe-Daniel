# Del Modelo al Servicio: Clasificación de Residuos (TIEL26)

[!\[CI](https://github.com/felipon13/dl-servicio-Felipe-Daniel/actions/workflows/ci.yml/badge.svg)](https://github.com/felipon13/dl-servicio-Felipe-Daniel/actions/workflows/ci.yml)

Servicio de inferencia que clasifica imágenes de residuos en **3 clases**: `inorganicos`, `organicos` y `reciclables`.
MobileNetV2 (transfer learning) optimizado a **TensorFlow Lite FP16**, servido con **FastAPI** en un contenedor **Docker**,
validado con **GitHub Actions** y desplegado en **AWS EC2** (Learner Lab).

**Equipo:** Felipe Araya y Daniel Angel · **Asignatura:** Machine Learning (TIEL26) · INACAP

\---

## Resultados (CPU, 100 peticiones, mismo hardware)

|Métrica|Original (.keras)|Optimizado (TFLite FP16)|Variación|
|-|-|-|-|
|Exactitud / F1-macro (DataPru, 722 imgs)|91,83 % / 0,917|91,97 % / 0,919|+0,15 % / +0,21 %|
|Tamaño del artefacto|9,22 MB|4,32 MB|−53,2 %|
|Latencia p50|255,60 ms|11,93 ms|−95,3 %|
|Latencia p95|386,28 ms ❌|13,55 ms ✅|−96,5 %|
|Throughput|3,53 req/s|80,05 req/s|×22,7|
|RAM en inferencia|1.048 MB|130 MB|−87,6 %|

Requisito del cliente: **< 300 ms por petición en CPU con ≤ 4 GB de RAM → cumplido.**
Detalle de las 4 variantes medidas (original, dynamic, FP16, INT8) en [`results/`](results/).

\---

## Estructura

```
├── .github/workflows/ci.yml     # lint + pruebas API + compuerta de calidad + build Docker
├── app/main.py                  # API FastAPI: /health y /predict
├── model/model\_fp16.tflite      # artefacto optimizado que se sirve
├── notebooks/01\_baseline.ipynb  # entrenamiento y métricas del baseline
├── scripts/convert\_tflite.py    # Keras -> TFLite (dynamic, FP16, INT8)
├── scripts/benchmark.py         # exactitud, p50/p95, throughput, RAM
├── tests/test\_api.py            # 7 pruebas de la API
├── tests/test\_model\_quality.py  # falla si exactitud < 85 %
├── tests/sample\_data/           # 60 imágenes (20 por clase) para la compuerta
├── deploy/ec2\_user\_data.sh      # despliegue automático en EC2
├── Dockerfile · requirements.txt · requirements-dev.txt · ruff.toml · pytest.ini
└── results/                     # resultados del benchmark (JSON)
```

\---

## API

|Método|Ruta|Descripción|
|-|-|-|
|GET|`/health`|Estado del servicio, modelo cargado y clases|
|POST|`/predict`|Recibe una imagen (`file`, JPG/PNG/WEBP, máx. 5 MB) y devuelve clase, confianza, probabilidades y latencia|
|GET|`/docs`|Documentación interactiva (Swagger)|

Ejemplo:

```bash
curl -X POST http://localhost:8000/predict -F "file=@botella.jpg;type=image/jpeg"
```

```json
{"clase": "reciclables", "confianza": 0.9992,
 "probabilidades": {"inorganicos": 0.0008, "organicos": 0.0, "reciclables": 0.9992},
 "latencia\_inferencia\_ms": 8.88, "latencia\_total\_ms": 62.13}
```

Validaciones: tipo de archivo (415), archivo vacío o corrupto (400), tamaño > 5 MB (413), sin archivo (422).
Cada petición queda registrada con su tiempo de respuesta en `logs/requests.log` y en la cabecera `X-Process-Time-ms`.

\---

## Ejecutar en modo local

### Opción A: con Docker

```bash
git clone https://github.com/felipon13/dl-servicio-Felipe-Daniel.git
cd dl-servicio-Felipe-Daniel
docker build -t dl-servicio .
docker run -d --name dl-servicio -p 8000:8000 dl-servicio
curl http://localhost:8000/health
```

### Opción B: sin Docker (Python 3.11)

```bash
pip install -r requirements-dev.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Pruebas: `pytest` · Lint: `ruff check app tests scripts`

\---

## Desplegar en AWS EC2 (Learner Lab) en menos de 10 minutos

La sesión del Learner Lab expira, así que el despliegue está automatizado (medido: **≈ 3 min** desde el lanzamiento).

1. **Start Lab** → consola AWS → **EC2 → Lanzar instancia**.
2. AMI **Amazon Linux 2023**, tipo **t3.medium** (2 vCPU, 4 GB), par de claves **vockey**, disco **16 GiB**.
3. Grupo de seguridad (nombre sin prefijo `sg-`) con dos reglas de entrada **IPv4**, origen **tu IP/32** (ver `https://checkip.amazonaws.com`):

   * SSH, puerto 22
   * TCP personalizado, puerto 8000
4. **Detalles avanzados → Datos de usuario**: pegar el contenido de [`deploy/ec2\_user\_data.sh`](deploy/ec2_user_data.sh).
5. **Lanzar** y esperar \~3–5 min. Probar `http://<IP-PUBLICA>:8000/health` y `http://<IP-PUBLICA>:8000/docs`.

Re-desplegar una versión nueva en una instancia existente: `sudo bash /home/ec2-user/dl-servicio/deploy/ec2\_user\_data.sh`
Log del despliegue: `/var/log/dl-servicio-deploy.log` · Log de peticiones: `/home/ec2-user/logs/requests.log`

> Si la regla del puerto 8000 queda como IPv6 al elegir "Mi IP", elimínela y créela de nuevo con la IPv4/32.

\---

## Integración continua

Cada `push` o `pull request` a `main` ejecuta 4 compuertas en orden:

1. **Lint** (`ruff`)
2. **Pruebas unitarias de la API** (`pytest tests/test\_api.py`)
3. **Calidad del modelo**: exactitud en `tests/sample\_data` ≥ `MIN\_ACCURACY` (85 %); si no, se bloquea el despliegue
4. **Build de la imagen Docker** + prueba de humo del contenedor (solo si las anteriores pasan)

Evidencia: ejecución #1 en verde, #2 en rojo provocado (umbral subido a 95 %, exactitud 93,33 %) y #3 en verde tras restaurarlo.

\---

## Seguridad

* Sin credenciales en el repositorio (`.gitignore`; usar *GitHub Secrets* si se agregan).
* Validación de tipo y tamaño de archivo en `/predict`.
* Contenedor con usuario sin privilegios; Security Group restringido a una IP.

## Uso de IA generativa

Se utilizaron Google Gemini y Claude (Anthropic) como apoyo en la estructura del repositorio, el código base y la
revisión de redacción. Todo el código fue ejecutado, verificado y comprendido por los integrantes.

