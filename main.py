import re
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import pipeline

# dair-ai/emotion par pehle se trained DistilBERT (wahi 6 emotions)
MODEL_NAME = "bhadresh-savani/distilbert-base-uncased-emotion"


def preprocess_text(text: str) -> str:
    text = text.lower().replace("'", "").replace("\u2019", "")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class TextInput(BaseModel):
    text : str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The sentence to analyze",
        json_schema_extra={"example": "I feel so happy and excited"}
        )

class PredictionResponse(BaseModel):
    text: str
    predicted_emotion: str
    confidence : float
    all_probabilities: dict[str, float]

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool

dl_model = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    dl_model["classifier"] = pipeline("text-classification", model=MODEL_NAME)
    yield
    dl_model.clear()


app = FastAPI(
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount('/static', StaticFiles(directory="static"), name="static")



"""
6. API Endpoints.
A. Server UI at homepage ('/')
B. Health Check Endpoint ('/health')
C. Predict Emotion Endpoint ('/predict')
"""

#A. Server UI at homepage ('/')
@app.get('/', include_in_schema=False)
def server_ui():
    return FileResponse('static/index.html')

#B. Health Check Endpoint ('/health')
@app.get('/health', response_model=HealthResponse)
def health_check():
    return HealthResponse(status="Server is running", model_loaded=bool(dl_model))

#C. Predict Emotion Endpoint ('/predict')
@app.post('/predict', response_model=PredictionResponse)
def predict_emotion(text_input: TextInput):
    classifier = dl_model.get("classifier")
    if classifier is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    cleaned_text = preprocess_text(text_input.text)
    if not cleaned_text:
        raise HTTPException(status_code=422, detail="Please write a sentence in English.")

    scores = classifier(cleaned_text, top_k=None, truncation=True, max_length=512)
    probs = {item["label"]: float(item["score"]) for item in scores}
    best = max(probs, key=probs.get)
    return PredictionResponse(
        text=text_input.text,
        predicted_emotion=best,
        confidence=probs[best],
        all_probabilities=probs,
    )