# Google Colab (Runtime > GPU) ke liye:  !python train_distilbert.py
import numpy as np
from datasets import load_dataset
from sklearn.metrics import classification_report, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments, pipeline, set_seed)

set_seed(42)
NAME = "distilbert-base-uncased"
data = load_dataset("dair-ai/emotion")
labels = data["train"].features["label"].names
tok = AutoTokenizer.from_pretrained(NAME)
enc = data.map(lambda b: tok(b["text"], truncation=True, padding="max_length", max_length=64),
               batched=True)

model = AutoModelForSequenceClassification.from_pretrained(
    NAME, num_labels=len(labels),
    id2label=dict(enumerate(labels)), label2id={l: i for i, l in enumerate(labels)})


def metrics(p):
    return {"macro_f1": f1_score(p.label_ids, p.predictions.argmax(1), average="macro")}


args = TrainingArguments(
    output_dir="checkpoints", num_train_epochs=3, learning_rate=2e-5,
    per_device_train_batch_size=32, per_device_eval_batch_size=64, weight_decay=0.01,
    eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
    metric_for_best_model="macro_f1", report_to="none")

trainer = Trainer(model=model, args=args, train_dataset=enc["train"],
                  eval_dataset=enc["validation"], compute_metrics=metrics)
trainer.train()

pred = trainer.predict(enc["test"]).predictions.argmax(1)
print(classification_report(data["test"]["label"], pred, target_names=labels, digits=3))

trainer.save_model("Artifacts_v2/distilbert")
tok.save_pretrained("Artifacts_v2/distilbert")

# wahi mushkil sentences jo eval_hard.py mein hain
CASES = [
    ("i am not happy at all", "sadness"),
    ("i keep smiling but i miss how things used to be", "sadness"),
    ("everyone thinks i am fine but i cry every night", "sadness"),
    ("after months of hard work i finally achieved my dream", "joy"),
    ("i have explained this ten times and nobody cares", "anger"),
    ("what if everything falls apart tomorrow", "fear"),
    ("even after all these years her smile makes my day", "love"),
    ("i did not expect to see you here", "surprise"),
]
clf = pipeline("text-classification", model=trainer.model, tokenizer=tok)
right = 0
for text, expected in CASES:
    got = clf(text)[0]["label"]
    right += got == expected
    print(f"expected={expected:8} got={got:8} | {text}")
print(f"{right}/{len(CASES)} correct")

trainer.save_model('Artifacts_v2/distilbert')
tok.save_pretrained('Artifacts_v2/distilbert')
