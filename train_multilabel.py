"""Multi-label emotion model (DistilBERT + GoEmotions). Run on a Colab GPU."""
import json
import re

import numpy as np
from datasets import load_dataset
from sklearn.metrics import classification_report, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments,
                          set_seed)

set_seed(42)
NAME = "distilbert-base-uncased"
LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
GROUPS = {
    "sadness": ["sadness", "disappointment", "grief", "remorse"],
    "joy": ["joy", "amusement", "excitement", "gratitude", "optimism", "pride", "relief"],
    "love": ["love", "caring"],
    "anger": ["anger", "annoyance", "disapproval", "disgust"],
    "fear": ["fear", "nervousness"],
    "surprise": ["surprise"],
}

raw = load_dataset("google-research-datasets/go_emotions", "simplified")
source = raw["train"].features["labels"].feature.names
to_ours = {source.index(s): LABELS.index(k) for k, v in GROUPS.items() for s in v}
neutral = source.index("neutral")
tok = AutoTokenizer.from_pretrained(NAME)


# keep rows with one of our emotions, or pure neutral (all zeros)
def useful(row):
    return row["labels"] == [neutral] or any(i in to_ours for i in row["labels"])


def encode(row):
    out = tok(row["text"], truncation=True, max_length=128)
    target = [0.0] * len(LABELS)
    for i in row["labels"]:
        if i in to_ours:
            target[to_ours[i]] = 1.0
    out["target"] = target  # new name, else datasets casts floats to int
    return out


data = raw.filter(useful).map(encode, remove_columns=raw["train"].column_names)
data = data.rename_column("target", "labels")
model = AutoModelForSequenceClassification.from_pretrained(
    NAME, num_labels=len(LABELS), problem_type="multi_label_classification",
    id2label=dict(enumerate(LABELS)), label2id={n: i for i, n in enumerate(LABELS)})


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def metrics(p):
    pred = sigmoid(p.predictions) > 0.5
    return {"macro_f1": f1_score(p.label_ids, pred, average="macro", zero_division=0)}


args = TrainingArguments(
    output_dir="checkpoints", num_train_epochs=3, learning_rate=3e-5,
    per_device_train_batch_size=32, per_device_eval_batch_size=64, weight_decay=0.01,
    eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
    metric_for_best_model="macro_f1", report_to="none")

trainer = Trainer(model=model, args=args, train_dataset=data["train"],
                  eval_dataset=data["validation"], compute_metrics=metrics,
                  data_collator=DataCollatorWithPadding(tok))
trainer.train()

# best threshold per emotion, chosen on validation only
val = trainer.predict(data["validation"])
vp, vy = sigmoid(val.predictions), val.label_ids
grid = np.arange(0.1, 0.91, 0.05)
thresholds = np.array([
    max(grid, key=lambda t: f1_score(vy[:, i], vp[:, i] > t, zero_division=0))
    for i in range(len(LABELS))])

test = trainer.predict(data["test"])
print(classification_report(test.label_ids, sigmoid(test.predictions) > thresholds,
                            target_names=LABELS, digits=3, zero_division=0))

trainer.save_model("emotion_multilabel")
tok.save_pretrained("emotion_multilabel")
with open("emotion_multilabel/thresholds.json", "w") as f:
    json.dump(dict(zip(LABELS, thresholds.tolist())), f)


def analyse(text):
    """Score each sentence separately, so long paragraphs keep every emotion."""
    import torch
    model.eval()
    for sentence in [s for s in re.split(r"(?<=[.!?])\s+|\bbut\b", text) if s.strip()]:
        enc = tok(sentence, return_tensors="pt", truncation=True, max_length=128).to(model.device)
        with torch.no_grad():
            p = model(**enc).logits.sigmoid()[0].cpu().numpy()
        found = {n: round(float(p[i]), 2) for i, n in enumerate(LABELS) if p[i] > thresholds[i]}
        print(f"  {sentence.strip()!r} -> {found or 'neutral / unsure'}")


for text in [
    "The cake was delicious but I am still angry at him.",
    "I love you so much.",
    "I am not happy at all.",
    "Oh great, my phone died again. Just what I needed.",
    "Someone is following me and threatening to hurt me.",
    "I finally got the job! I am scared I will mess it up though.",
]:
    print(text)
    analyse(text)
