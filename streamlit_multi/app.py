import html
import json
import re

import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO = "KeshavVerse/emotion-multilabel"
EMOJI = {"sadness": "\U0001F622", "joy": "\U0001F604", "love": "\u2764\uFE0F",
         "anger": "\U0001F620", "fear": "\U0001F628", "surprise": "\U0001F632"}
COLORS = {"sadness": "#5b7fde", "joy": "#f2b705", "love": "#e85d75",
          "anger": "#e4572e", "fear": "#8b5fbf", "surprise": "#17bebb"}


@st.cache_resource(show_spinner="Loading model...")
def load():
    tok = AutoTokenizer.from_pretrained(REPO)
    model = AutoModelForSequenceClassification.from_pretrained(REPO).eval()
    with open(hf_hub_download(REPO, "thresholds.json")) as f:
        return tok, model, json.load(f)


def split(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+|\bbut\b", text)
    return [p.strip() for p in parts if p.strip()]


def scores(sentence):
    tok, model, _ = load()
    enc = tok(sentence, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        probs = model(**enc).logits.sigmoid()[0].tolist()
    return {model.config.id2label[i]: p for i, p in enumerate(probs)}


def chip(name, p):
    return (f'<span class="chip" style="border-color:{COLORS[name]}">'
            f'{EMOJI[name]} {name.title()} {p:.0%}</span>')


st.set_page_config(page_title="Moodline", page_icon="\U0001F3AD")
st.markdown("""<style>
.stApp {background: linear-gradient(160deg, #0e0f14, #1c1e29); color: #f2f0ea;}
.stApp h1, .stApp h3, .stApp label p {color: #f2f0ea;}
.card {border-radius: 18px; padding: 16px 20px; background: #16171f; margin: 10px 0;}
.chip {display: inline-block; border: 2px solid; border-radius: 99px; padding: 4px 14px; margin: 6px 6px 0 0;}
</style>""", unsafe_allow_html=True)

st.title("Moodline")
st.caption("Finds every emotion in your text, sentence by sentence")
text = st.text_area("Write in English", max_chars=2000,
                    placeholder="I finally got the job! I am scared I will mess it up though.")

if st.button("Read the mood", use_container_width=True) and text.strip():
    thresholds = load()[2]
    overall, cards = {}, []
    for sentence in split(text):
        found = {n: p for n, p in scores(sentence).items() if p > thresholds[n]}
        for n, p in found.items():
            overall[n] = max(p, overall.get(n, 0))
        chips = "".join(chip(n, p) for n, p in sorted(found.items(), key=lambda x: -x[1]))
        cards.append(f'<div class="card">{html.escape(sentence)}<br>'
                     f'{chips or "<i>neutral / unsure</i>"}</div>')

    st.subheader("Emotions found")
    if overall:
        st.markdown("".join(chip(n, p) for n, p in sorted(overall.items(), key=lambda x: -x[1])),
                    unsafe_allow_html=True)
    else:
        st.write("No clear emotion found.")
    st.subheader("Sentence by sentence")
    st.markdown("".join(cards), unsafe_allow_html=True)
