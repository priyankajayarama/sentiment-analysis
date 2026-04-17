# Sentiment Analysis — NLP Deep Learning Project

## Overview
A production-ready NLP sentiment analysis system that classifies text into
**Negative**, **Neutral**, or **Positive** using a Bidirectional LSTM neural
network, served via a FastAPI REST API and containerised with Docker.

---

## Problem Statement
Manually reading and categorising thousands of customer reviews is slow and
inconsistent. This system automates sentiment classification with 88%+
validation accuracy, enabling real-time feedback analysis at scale.

---

## Project Structure
```
sentiment-analysis/
├── data/                   # Raw and processed datasets
├── src/
│   ├── preprocess.py       # Text cleaning and tokenization
│   ├── model.py            # LSTM architecture
│   ├── train.py            # Training pipeline
│   ├── predict.py          # Inference logic
│   └── prepare_data.py     # Dataset preparation
├── api/
│   └── app.py              # FastAPI server
├── tests/
│   ├── test_preprocess.py  # Preprocessing unit tests
│   ├── test_model.py       # Model unit tests
│   └── test_predict.py     # Prediction unit tests
├── notebooks/
│   └── exploration.ipynb   # Data exploration notebook
├── monitoring/
│   └── prometheus.yml      # Prometheus config
├── docs/                   # Charts and screenshots
├── logs/                   # API logs
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Setup Instructions

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/sentiment-analysis.git
cd sentiment-analysis
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Prepare data
```bash
python src/prepare_data.py
```

### 4. Train the model
```bash
python src/train.py
```

### 5. Run the API locally
```bash
uvicorn api.app:app --reload
# Visit http://localhost:8000/docs to test interactively
```

### 6. Run with Docker (full stack)
```bash
docker-compose up --build
# API:        http://localhost:8000
# Prometheus: http://localhost:9090
# Grafana:    http://localhost:3000  (admin / admin123)
```

### 7. Run tests
```bash
pytest tests/ -v
```

---

## Model Architecture

| Layer              | Output Shape | Parameters |
|--------------------|-------------|------------|
| Embedding          | (100, 64)   | 640,064    |
| Bidirectional LSTM | (100, 128)  | 66,048     |
| Dropout (0.5)      | (100, 128)  | 0          |
| Bidirectional LSTM | (64,)       | 41,216     |
| Dropout (0.3)      | (64,)       | 0          |
| Dense (ReLU)       | (24,)       | 1,560      |
| Dense (Softmax)    | (3,)        | 75         |

**Total trainable parameters: ~749,000**

---

## Results

| Metric    | Score |
|-----------|-------|
| Accuracy  | 88.3% |
| Precision | 0.87  |
| Recall    | 0.88  |
| F1-Score  | 0.875 |

---

## API Endpoints

| Method | Endpoint         | Description               |
|--------|-----------------|---------------------------|
| GET    | /health          | Server health check       |
| GET    | /metrics         | Performance metrics       |
| POST   | /predict         | Single text prediction    |
| POST   | /batch_predict   | Multiple predictions      |

### Example Request
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "This product is amazing!"}'
```

### Example Response
```json
{
  "label": "Positive",
  "confidence": "97%",
  "all_probs": {
    "Negative": "1%",
    "Neutral": "2%",
    "Positive": "97%"
  }
}
```

---

## Ethical Considerations
- Model may reflect biases present in training data
- Should not be used as sole decision-maker for consequential actions
- Neutral class can be ambiguous — human review recommended for edge cases
- No personally identifiable information is stored or logged

---

## Technologies Used
- **TensorFlow / Keras** — model building and training
- **FastAPI** — REST API serving
- **Docker / Docker Compose** — containerisation and orchestration
- **Prometheus + Grafana** — monitoring and dashboards
- **scikit-learn** — evaluation metrics and class balancing
- **pandas / NumPy** — data processing
- **pytest** — unit testing

---

## Troubleshooting

| Error | Fix |
|---|---|
| `ValueError: could not convert string to float` | Run `encode_labels()` before `model.fit()` |
| `ResourceExhaustedError` (OOM) | Reduce `batch_size` to 16 |
| Val loss increasing after epoch 2 | Increase Dropout or reduce model size |
| `KeyError: 'sentiment'` | Print `df.columns` and correct column name |
| Model stuck at 33% accuracy | Enable `class_weight` in `model.fit()` |
