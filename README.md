# Moodline: Emotion Detection from Text

Detects 6 emotions (sadness, joy, love, anger, fear, surprise) in English text.

The project started from a Sheryians AI School YouTube tutorial with a BiGRU model. I retrained it, audited its failures and then fine-tuned a multi-label DistilBERT model.

## Models

| | Baseline | Multi-label |
|---|---|---|
| Model | Bidirectional GRU | DistilBERT |
| Dataset | `dair-ai/emotion` | GoEmotions |
| Output | one emotion | several emotions |
| Test macro F1 | 0.876 | 0.693 |
| Served with | FastAPI, Docker, `streamlit_demo/` | `streamlit_multi/` |

The two scores are not comparable: the datasets and tasks differ. The baseline's test accuracy is 91.3%.

Multi-label weights: https://huggingface.co/KeshavVerse/emotion-multilabel

## What the audit of the baseline showed

- Text after 50 tokens was ignored.
- Joy was often predicted as love.
- Confidence was too high on many wrong predictions.

The multi-label app splits text into sentences (and on "but") so that each part is scored.

## Files

- `train.py`: trains the BiGRU baseline
- `train_multilabel.py`: trains the multi-label model (Colab GPU)
- `audit.py`: class distribution, confusion matrix and calibration check

## Run the API with Docker

    docker build -t emotion-app .
    docker run -p 8000:8000 emotion-app

Open http://127.0.0.1:8000

## Limitations

- Sarcasm is often missed.
- Anger precision of the multi-label model is low (about 0.60).
- The CI pipeline tests the baseline API only.
