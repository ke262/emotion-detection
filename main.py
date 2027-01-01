import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import pipeline


# ==========================================
# 1. MODEL CONFIGURATION
# ==========================================

MODEL_NAME = "Artifacts_v2/distilbert"


# ==========================================
# 2. REQUEST AND RESPONSE MODELS
# ==========================================

class TextInput(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Text for emotion detection",
        json_schema_extra={
            "example": "I feel so happy and excited"
        }
    )


class PredictionResponse(BaseModel):
    text: str
    predicted_emotion: str
    confidence: float
    all_probabilities: dict[str, float]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


# ==========================================
# 3. MODEL LOADING
# ==========================================

dl_model = {}


@asynccontextmanager
async def lifespan(app: FastAPI):

    if not os.path.isdir(MODEL_NAME):
        raise RuntimeError(
            f"Model directory not found: {MODEL_NAME}"
        )

    dl_model["classifier"] = pipeline(
        "text-classification",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=-1
    )

    print("Custom DistilBERT model loaded successfully!")

    yield

    dl_model.clear()


# ==========================================
# 4. FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Emotion Detection API",
    description="DistilBERT based emotion classification",
    version="2.0",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# 5. STATIC FILES
# ==========================================

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)


# ==========================================
# 6. API ENDPOINTS
# ==========================================

@app.get("/", include_in_schema=False)
def server_ui():

    return FileResponse("static/index.html")


@app.get("/health", response_model=HealthResponse)
def health_check():

    return HealthResponse(
        status="Server is running",
        model_loaded=bool(dl_model)
    )


@app.post("/predict", response_model=PredictionResponse)
def predict_emotion(text_input: TextInput):

    classifier = dl_model.get("classifier")

    if classifier is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded yet."
        )

    original_text = text_input.text.strip()

    if not original_text:
        raise HTTPException(
            status_code=422,
            detail="Please enter valid text."
        )

    try:

        scores = classifier(
            original_text,
            top_k=None,
            truncation=True,
            max_length=64
        )

        probs = {
            item["label"]: float(item["score"])
            for item in scores
        }

        best_emotion = max(
            probs,
            key=probs.get
        )

        return PredictionResponse(
            text=original_text,
            predicted_emotion=best_emotion,
            confidence=probs[best_emotion],
            all_probabilities=probs
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )
