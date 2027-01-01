import pickle
import re
from pathlib import Path

import numpy as np
import streamlit as st
from keras.models import load_model
from keras.preprocessing.sequence import pad_sequences

ART = Path(__file__).resolve().parent.parent / "Artifacts_v2"
LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]


@st.cache_resource
def load():
    with open(ART / "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    return load_model(ART / "BiGRU_Model.keras"), tokenizer


st.title("Emotion Detection")
text = st.text_area("Write a sentence in English", max_chars=2000)

if st.button("Read the mood") and text.strip():
    model, tokenizer = load()
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower().replace("'", ""))
    x = pad_sequences(tokenizer.texts_to_sequences([clean]),
                      maxlen=50, padding="post", truncating="post")
    probs = model.predict(x, verbose=0)[0]
    best = int(np.argmax(probs))
    st.subheader(f"{LABELS[best].title()} ({probs[best]:.1%})")
    st.bar_chart({"probability": dict(zip(LABELS, probs.tolist()))})
