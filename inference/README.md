# Intent Classification API with TinyBERT – Inference Setup

Complete REST API for real-time intent classification using TinyBERT ONNX models optimized for edge devices (RPI4).

## Quick Start

### 1. Navigate to project root

```bash
cd /tinyBert-Onnx
```

### 2. Activate Conda environment

```bash
conda activate tinybert-onnx
```

### 3. Run FastAPI service (using quantized model by default)

```bash
cd inference
USE_QUANT=1 python app.py
```

**Service runs on:**
```
→ http://localhost:8000
```

---

## Available Endpoints

### Health Check

Verifies which models are loaded and their status:

```bash
curl -X GET http://localhost:8000/health
```

**Response**:
```json
{
  "status": "ok",
  "fp32_loaded": true,
  "quant_loaded": true,
  "default_model": "quant",
  "max_len": 128
}
```

**With jq for formatted output**:
```bash
curl -X GET http://localhost:8000/health | jq
```

---

### Predict Intent

Sends Spanish text and receives the classified intent:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "¿Qué medicamentos debo tomar?"}'
```

**Request body**:
```json
{
  "text": "¿Qué medicamentos debo tomar?"
}
```

**Response**:
```json
{
  "model_used": "quant",
  "input": "¿Qué medicamentos debo tomar?",
  "prediction": "consulta::saraBrain::consultar_medicacion",
  "confidence": 0.89,
  "probabilities": {
    "accion::agente_externo": 0.001,
    "accion::error::fuera_contexto": 0.012,
    "accion::mensajeria::enviar_mensaje": 0.005,
    "accion::saraFarma::leer_medicamento": 0.002,
    "consulta::agenda::consultar_eventos": 0.008,
    "consulta::error::fuera_contexto": 0.015,
    "consulta::saraBrain::consultar_medicacion": 0.89,
    "consulta::saraBrain::responder_pregunta": 0.025,
    "tarea::agenda::crear_evento": 0.018,
    "tarea::error::fuera_contexto": 0.022
  }
}
```

**With jq for formatted output**:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "¿Qué medicamentos debo tomar?"}' | jq
```

---

## Quick Test

Once the API is running, test it immediately:

```bash
# Check health status
curl http://localhost:8000/health | jq

# Test a prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Necesito contactar a un especialista"}' | jq
```

Expected output for the prediction:
```json
{
  "prediction": "accion::agente_externo",
  "confidence": 0.95
}
```

---

## Complete Test Suite

Run all 10 intent classes (2 examples per class):

```bash
cd inference/tools
bash test_clasificador.sh
```

**What it tests**:
- 10 intent categories
- 2 examples per class (20 total predictions)
- Formats responses with jq (if available)
- Validates classification accuracy visually

**Sample output**:
```
Clase: accion::agente_externo
Pregunta: Conecta con el agente externo por favor
✓ Predicción: accion::agente_externo (0.98, modelo: quant)
  Top 3 clases:
    - accion::agente_externo: 98%
    - accion::error::fuera_contexto: 1%
    - consulta::error::fuera_contexto: 0%
```

---

## Configuration

### Environment Variables

```bash
# Use INT8 quantized model (recommended for RPI4)
USE_QUANT=1

# Use FP32 model (not tested on RPI4)
USE_QUANT=0

# Change port
PORT=9000

# Change host
HOST=0.0.0.0

# Example: Run on different port with FP32
USE_QUANT=0 PORT=9000 python app.py
```

### Model Selection

```bash
# Default: Quantized model (recommended for RPI4)
python app.py

# Force FP32 model
USE_QUANT=0 python app.py

# Force port 8000 (default)
python app.py

# Custom configuration
HOST=127.0.0.1 PORT=8001 USE_QUANT=1 python app.py
```

---

## Performance Benchmarks

### Inference Latency (RPI4 - Cortex A72, 8GB RAM)

Performance validated on Raspberry Pi 4 (8GB RAM):

| Model | Latency | Memory | Model Size | Status |
|-------|---------|--------|------------|--------|
| INT8 Quantized | 69ms (avg, 66-91ms range) | ~200MB | 13MB | Validated |

**Recommendation**: Use quantized INT8 model on RPI4. This is the only model that has been validated on RPI4.

---

## Model Information

### Quantized Model (Recommended for RPI4)
- **File**: `model/tinybert_intents_quant.onnx`
- **Size**: 13MB (INT8)
- **Latency**: 69ms average (66-91ms range) on RPI4
- **Memory**: ~200MB peak on RPI4
- **Accuracy**: 91.74% (training), 100% (inference test validation)
- **Status**: Validated and recommended

### FP32 Model
- **File**: `model/tinybert_intents.onnx`
- **Size**: 50MB
- **Status**: Available but not tested on RPI4. Use INT8 quantized model for production.

---

## Intent Classes (10 Categories)

```
1. accion::agente_externo              (Connect to external agent)
2. accion::error::fuera_contexto       (Out of scope action)
3. accion::mensajeria::enviar_mensaje  (Send message)
4. accion::saraFarma::leer_medicamento (Read medication label)
5. consulta::agenda::consultar_eventos (Query calendar events)
6. consulta::error::fuera_contexto     (Out of scope query)
7. consulta::saraBrain::consultar_medicacion (Query medications)
8. consulta::saraBrain::responder_pregunta   (Answer question)
9. tarea::agenda::crear_evento         (Create calendar event)
10. tarea::error::fuera_contexto       (Out of scope task)
```

---

## Troubleshooting

### "Connection refused" on localhost:8000

**Cause**: API server not running or port already in use

**Solution**:
```bash
# Check if port 8000 is in use
lsof -i :8000

# Kill existing process
kill -9 $(lsof -t -i :8000)

# Run on different port
PORT=9000 python app.py
```

### "No ONNX models found"

**Cause**: Models not in `model/` directory

**Solution**:
```bash
# Copy models from training output
cp ../training/output/model/* model/

# Or run training first
cd ../training
python src/main.py \
  --dataset data/dataset_sara_intents_naturales.csv \
  --config config/training_config.yaml \
  --output-dir ../inference/model/
```

### High latency (>500ms per prediction)

**Causes & Solutions**:
1. Using FP32 instead of INT8: `USE_QUANT=1`
2. System under memory pressure: Check RAM with `free -h`
3. CPU under load: Reduce concurrent requests

### Test script fails to connect

**Cause**: API not running

**Solution**:
```bash
# Terminal 1: Start API
python app.py

# Terminal 2: Run tests
cd tools
bash test_clasificador.sh
```

---

## Integration Examples

### Python Client

```python
import requests

# Start API first: python app.py

response = requests.post(
    "http://localhost:8000/predict",
    json={"text": "¿Qué medicamentos debo tomar?"}
)

result = response.json()
print(f"Intent: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
```

### Bash Script

```bash
#!/bin/bash
TEXT="Envía un mensaje a mi esposa"
RESPONSE=$(curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"$TEXT\"}")

INTENT=$(echo $RESPONSE | jq -r '.prediction')
CONFIDENCE=$(echo $RESPONSE | jq -r '.confidence')

echo "Intent: $INTENT (${CONFIDENCE}%)"
```

---

## Interactive API Documentation

Once the server is running, FastAPI automatically generates interactive API documentation:

```
→ http://localhost:8000/docs        (Swagger UI)
→ http://localhost:8000/redoc       (ReDoc)
```

Browse these to see all endpoints and try requests directly.

---

## Production Deployment

### Using Systemd Service (RPI4)

Create `/etc/systemd/system/tinybert-inference.service`:

```ini
[Unit]
Description=TinyBERT Inference API
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=/tinyBert-Onnx/inference
Environment="PATH=/home/pi/miniforge3/envs/tinybert-onnx/bin"
Environment="USE_QUANT=1"
ExecStart=/home/pi/miniforge3/envs/tinybert-onnx/bin/python app.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl enable tinybert-inference
sudo systemctl start tinybert-inference
sudo systemctl status tinybert-inference
```

### Using Gunicorn (Multiple Workers)

```bash
conda activate tinybert-onnx
pip install gunicorn

cd inference
gunicorn -w 2 -b 0.0.0.0:8000 --timeout 300 app:app
```

---

## Files Structure

```
inference/
├── README.md                    (this file)
├── app.py                       (FastAPI server)
├── model/
│   ├── tinybert_intents.onnx           (FP32, ~50MB, not tested)
│   ├── tinybert_intents_quant.onnx     (INT8, ~13MB, validated)
│   ├── label_encoder.pkl               (class mapping)
│   ├── id2label.json                   (ID→label)
│   └── tokenizer/
│       ├── vocab.txt
│       ├── tokenizer.json
│       ├── tokenizer_config.json
│       └── special_tokens_map.json
├── tools/
│   └── test_clasificador.sh     (test suite)
└── logs/
    └── (created at runtime)
```

---

## References

- Project: https://github.com/ovelazquezj/tinyBert-Onnx
- TinyBERT: https://arxiv.org/abs/1909.10341
- FastAPI Docs: https://fastapi.tiangolo.com/
- ONNX Runtime: https://onnxruntime.ai/

---

**Version**: 1.0.0
**Last Updated**: 2025-12-15
**Author**: Omar Velázquez
**Status**: Production Ready (Validated on RPI4 8GB)
