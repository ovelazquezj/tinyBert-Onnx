import os
import json
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer
import onnxruntime as ort

# ------------------------
# Rutas por defecto
# ------------------------
ONNX_FP32  = os.getenv("ONNX_FP32",  "model/tinybert_intents.onnx")
ONNX_QUANT = os.getenv("ONNX_QUANT", "model/tinybert_intents_quant.onnx")
TOKENIZER_PATH = os.getenv("TOKENIZER_PATH", "model/tokenizer")
LABEL_ENCODER_PATH = os.getenv("LABEL_ENCODER_PATH", "model/label_encoder.pkl")
ID2LABEL_PATH = os.getenv("ID2LABEL_PATH", "model/id2label.json")
MAX_LEN = int(os.getenv("MAX_LEN", "128"))

# Elegir modelo por defecto (0=fp32, 1=quant) si el archivo existe
USE_QUANT_DEFAULT = os.getenv("USE_QUANT", "0") == "1"

# ------------------------
# Carga de artefactos
# ------------------------
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
label_encoder = joblib.load(LABEL_ENCODER_PATH)
with open(ID2LABEL_PATH, "r") as f:
    id2label = {int(k): v for k, v in json.load(f).items()}

# Sesiones ONNX (cargamos la que exista; si hay ambas, cargamos ambas)
providers = ["CPUExecutionProvider"]

def maybe_session(path):
    return ort.InferenceSession(path, providers=providers) if os.path.exists(path) else None

session_fp32  = maybe_session(ONNX_FP32)
session_quant = maybe_session(ONNX_QUANT)

if session_fp32 is None and session_quant is None:
    raise FileNotFoundError("No se encontró ningún modelo ONNX. Coloca tinybert_intents.onnx y/o tinybert_intents_quant.onnx")

default_session = session_quant if (USE_QUANT_DEFAULT and session_quant is not None) else (session_fp32 or session_quant)
default_kind = "quant" if default_session is session_quant else "fp32"

# ------------------------
# API
# ------------------------
app = FastAPI(title="TinyBERT Intents API", version="1.1")

class Query(BaseModel):
    text: str
    # opcional: forzar uso de cuantizado o fp32 por petición
    quantized: bool | None = None

@app.get("/health")
def health():
    return {
        "fp32_loaded": session_fp32 is not None,
        "quant_loaded": session_quant is not None,
        "default_model": default_kind,
        "max_len": MAX_LEN
    }

@app.post("/predict")
def predict(query: Query):
    # elegir sesión según preferencia de la petición o la predeterminada
    use_quant = query.quantized if query.quantized is not None else (default_session is session_quant)
    session = session_quant if (use_quant and session_quant is not None) else (session_fp32 or session_quant)
    model_kind = "quant" if session is session_quant else "fp32"

    # tokenización
    inputs = tokenizer(
        query.text,
        return_tensors="np",
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN
    )

    ort_inputs = {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"],
        "token_type_ids": inputs.get("token_type_ids", np.zeros_like(inputs["input_ids"]))
    }

    logits = session.run(None, ort_inputs)[0]
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)

    pred_id = int(np.argmax(probs, axis=1)[0])
    pred_label = id2label[pred_id]

    return {
        "model_used": model_kind,
        "input": query.text,
        "prediction": pred_label,
        "probabilities": {id2label[i]: float(p) for i, p in enumerate(probs[0])}
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
