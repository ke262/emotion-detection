import numpy as np
from datasets import load_dataset
from keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences

data = load_dataset("dair-ai/emotion")

# tokenizer sirf train data se seekhega
tokenizer = Tokenizer(num_words=10000, oov_token="<unk>")
tokenizer.fit_on_texts(data["train"]["text"])

def prepare(split):
    seq = tokenizer.texts_to_sequences(data[split]["text"])
    x = pad_sequences(seq, maxlen=50, padding="post", truncating="post")
    y = np.array(data[split]["label"])
    return x, y

x_train, y_train = prepare("train")
x_val, y_val = prepare("validation")
x_test, y_test = prepare("test")

print(x_train.shape, x_val.shape, x_test.shape)
print(x_train[0])

import os
import pickle
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report
from keras.models import Sequential
from keras.layers import Input, Embedding, Bidirectional, GRU, Dropout, Dense
from keras.callbacks import EarlyStopping

# kam examples wali classes ko zyada importance
weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)

model = Sequential([
    Input(shape=(50,)),
    Embedding(input_dim=10000, output_dim=128, mask_zero=True),  # padding zeros ignore
    Bidirectional(GRU(64)),
    Dropout(0.5),
    Dense(6, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

early = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)

model.fit(x_train, y_train,
          validation_data=(x_val, y_val),  # test nahi, validation
          epochs=10, batch_size=32,
          class_weight=dict(enumerate(weights)),
          callbacks=[early])

pred = model.predict(x_test).argmax(axis=1)
print(classification_report(y_test, pred, digits=3,
      target_names=data["train"].features["label"].names))

# naye folder mein save, purana model safe rahega
os.makedirs("Artifacts_v2", exist_ok=True)
model.save("Artifacts_v2/BiGRU_Model.keras")
with open("Artifacts_v2/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)