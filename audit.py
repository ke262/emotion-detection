"""Audit a trained emotion model without retraining it.
BiGRU:      python audit.py bigru
DistilBERT: python audit.py path/to/distilbert_folder
"""
import pickle
import re
import sys
from collections import Counter

import numpy as np
from datasets import load_dataset
from sklearn.metrics import classification_report, confusion_matrix

target = sys.argv[1] if len(sys.argv) > 1 else "bigru"
data = load_dataset("dair-ai/emotion")
names = data["train"].features["label"].names
splits = ["train", "validation", "test"]
texts = {s: list(data[s]["text"]) for s in splits}
y = {s: np.array(data[s]["label"]) for s in splits}

print("Label order:", dict(enumerate(names)))
for s in splits:
    n = np.bincount(y[s], minlength=len(names))
    print(s, len(y[s]), {k: f"{v} ({v / len(y[s]):.1%})" for k, v in zip(names, n)})

train_set = set(texts["train"])
for s in ["validation", "test"]:
    print(f"{s}: {sum(t in train_set for t in texts[s])} texts also in train")
counts = Counter(texts["train"])
labels_of = {}
for t, l in zip(texts["train"], y["train"]):
    labels_of.setdefault(t, set()).add(int(l))
print("Duplicate train texts:", sum(c - 1 for c in counts.values()),
      "| same text with different labels:", sum(len(v) > 1 for v in labels_of.values()))

if target == "bigru":
    from keras.models import load_model
    from keras.preprocessing.sequence import pad_sequences
    model = load_model("Artifacts_v2/BiGRU_Model.keras")
    with open("Artifacts_v2/tokenizer.pkl", "rb") as f:
        tok = pickle.load(f)
    max_len = 50

    def encode(batch):
        clean = [re.sub(r"[^a-z0-9\s]", " ", t.lower().replace("'", "")) for t in batch]
        return tok.texts_to_sequences(clean)

    def predict(batch):
        x = pad_sequences(encode(batch), maxlen=max_len, padding="post", truncating="post")
        return model.predict(x, verbose=0)
    lengths = {s: np.array([len(q) for q in encode(texts[s])]) for s in splits}
    ids = [i for q in encode(texts["test"]) for i in q]
    print(f"Test unknown-word rate: {ids.count(tok.word_index[tok.oov_token]) / len(ids):.1%}")
else:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(target)
    model = AutoModelForSequenceClassification.from_pretrained(target).eval()
    max_len = 64
    order = [model.config.id2label[i].lower() for i in range(len(names))]
    print("Model label order:", order)
    assert order == names, "Label mapping mismatch"

    def predict(batch):
        out = []
        for i in range(0, len(batch), 64):
            enc = tok(batch[i:i + 64], truncation=True, max_length=max_len,
                      padding=True, return_tensors="pt")
            with torch.no_grad():
                out.append(model(**enc).logits.softmax(-1).numpy())
        return np.vstack(out)
    lengths = {s: np.array([len(q) for q in tok(texts[s])["input_ids"]]) for s in splits}

for s in splits:
    q = lengths[s]
    print(f"{s} length: median {np.median(q):.0f}, p99 {np.percentile(q, 99):.0f}, "
          f"max {q.max()}, truncated at {max_len}: {(q > max_len).mean():.2%}")

probs = {s: predict(texts[s]) for s in ["validation", "test"]}
pred = probs["test"].argmax(1)
ids = list(range(len(names)))
print(classification_report(y["test"], pred, labels=ids, target_names=names,
                            digits=3, zero_division=0))
print("Confusion matrix (rows = true, columns = predicted)", names)
print(confusion_matrix(y["test"], pred, labels=ids))


def scale(p, t):
    z = np.log(np.clip(p, 1e-12, 1)) / t
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def ece(p, truth, bins=10):
    conf, ok = p.max(1), p.argmax(1) == truth
    total = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            total += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return total


def nll(t):
    p = scale(probs["validation"], t)
    return -np.log(p[np.arange(len(p)), y["validation"]] + 1e-12).mean()


best_t = min(np.linspace(0.5, 5, 451), key=nll)
print(f"Temperature (fit on validation): {best_t:.2f}")
print(f"Test ECE before {ece(probs['test'], y['test']):.4f} "
      f"after {ece(scale(probs['test'], best_t), y['test']):.4f}")
wrong = (pred != y["test"]) & (probs["test"].max(1) > 0.9)
print(f"Wrong with >90% confidence: {wrong.sum()} of {(pred != y['test']).sum()} errors")
for i in np.where(wrong)[0][:10]:
    print(f"  true={names[y['test'][i]]} pred={names[pred[i]]} | {texts['test'][i]}")
