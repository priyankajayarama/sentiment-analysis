import sys
import time
import logging
sys.path.append('../src')

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from predict import load_artifacts, predict

# ---- Logging ----
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('../logs/api.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ---- App setup ----
app = FastAPI(
    title="Sentiment Analysis API",
    description="Classifies text as Negative, Neutral, or Positive using a Bidirectional LSTM.",
    version="1.0.0"
)

# Load model once at startup
logger.info("Loading model and tokenizer...")
model, tokenizer = load_artifacts()
logger.info("Model loaded successfully.")

# ---- Request/Response models ----
class TextInput(BaseModel):
    text: str

class BatchInput(BaseModel):
    texts: List[str]

class PredictionResult(BaseModel):
    label: str
    confidence: str
    all_probs: dict

# ---- Metrics tracking ----
metrics = {
    "total_requests": 0,
    "total_errors": 0,
    "total_latency_ms": 0
}

# ---- Endpoints ----
@app.get("/health")
def health():
    return {"status": "ok", "model": "BiLSTM Sentiment Classifier", "version": "1.0.0"}

@app.get("/metrics")
def get_metrics():
    avg_latency = (
        metrics["total_latency_ms"] / metrics["total_requests"]
        if metrics["total_requests"] > 0 else 0
    )
    return {
        "total_requests":  metrics["total_requests"],
        "total_errors":    metrics["total_errors"],
        "avg_latency_ms":  round(avg_latency, 2),
        "error_rate":      f"{(metrics['total_errors'] / max(metrics['total_requests'], 1)) * 100:.1f}%"
    }

@app.post("/predict", response_model=PredictionResult)
def predict_sentiment(input: TextInput):
    if not input.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    start = time.time()
    try:
        result = predict(input.text, model, tokenizer)
        metrics["total_requests"] += 1
        metrics["total_latency_ms"] += (time.time() - start) * 1000
        logger.info(f"Prediction: '{input.text[:50]}' -> {result['label']}")
        return result
    except Exception as e:
        metrics["total_errors"] += 1
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch_predict")
def batch_predict(input: BatchInput):
    if not input.texts:
        raise HTTPException(status_code=400, detail="Texts list cannot be empty.")

    results = []
    for text in input.texts:
        try:
            result = predict(text, model, tokenizer)
            results.append({"text": text, **result})
            metrics["total_requests"] += 1
        except Exception as e:
            metrics["total_errors"] += 1
            results.append({"text": text, "error": str(e)})

    return {"predictions": results, "count": len(results)}

# Run with: uvicorn app:app --reload
# Docs at:  http://localhost:8000/docs
