# Emotion Detection from Text

Classifies English text into 6 emotions (sadness, joy, love, anger, fear, surprise) using a Bidirectional GRU, served with FastAPI.

Started from a Sheryians AI School YouTube tutorial. My changes: validation-based early stopping, padding mask, macro F1 reporting, Docker and CI/CD.

## Results (test set, 2000 samples)

| Metric | Score |
|---|---|
| Accuracy | 91.3% |
| Macro F1 | 0.876 |

Dataset: `dair-ai/emotion`

## Run with Docker

    docker build -t emotion-app .
    docker run -p 8000:8000 emotion-app

Open http://127.0.0.1:8000

## Limitations

- Precision is low for love (0.67) and surprise (0.67).
- Short sentences and negation can be misclassified.
