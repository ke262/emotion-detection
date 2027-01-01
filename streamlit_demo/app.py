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


EMOJI = ["\U0001F622", "\U0001F604", "\u2764\uFE0F", "\U0001F620", "\U0001F628", "\U0001F632"]
COLORS = ["#5b7fde", "#f2b705", "#e85d75", "#e4572e", "#8b5fbf", "#17bebb"]

st.set_page_config(page_title="Moodline", page_icon="\U0001F3AD")
st.markdown("""<style>
.stApp {background: linear-gradient(160deg, #0e0f14, #1c1e29); color: #f2f0ea;}
.stApp h1, .stApp label p {color: #f2f0ea;}
.card {border-radius: 24px; padding: 24px; text-align: center; background: #16171f; margin: 16px 0;}
.bar {height: 10px; border-radius: 99px; background: #2a2c38; margin-bottom: 12px;}
.bar div {height: 10px; border-radius: 99px;}
</style>""", unsafe_allow_html=True)

st.title("Moodline")
st.caption("Reads the mood inside a sentence")
text = st.text_area("Write a sentence in English", max_chars=2000,
                    placeholder="i feel so happy today")

if st.button("Read the mood", use_container_width=True) and text.strip():
    model, tokenizer = load()
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower().replace("'", ""))
    x = pad_sequences(tokenizer.texts_to_sequences([clean]),
                      maxlen=50, padding="post", truncating="post")
    probs = model.predict(x, verbose=0)[0]
    best = int(np.argmax(probs))
    st.markdown(f"""<div class="card" style="border: 2px solid {COLORS[best]}">
<div style="font-size:64px">{EMOJI[best]}</div>
<div style="font-size:36px; color:{COLORS[best]}">{LABELS[best].title()}</div>
<div>{probs[best]:.1%} confidence</div></div>""", unsafe_allow_html=True)
    for i in np.argsort(probs)[::-1]:
        st.markdown(f"""{EMOJI[i]} {LABELS[i].title()} - {probs[i]:.1%}
<div class="bar"><div style="width:{probs[i] * 100:.1f}%; background:{COLORS[i]}"></div></div>""",
                    unsafe_allow_html=True)
