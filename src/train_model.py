import os
import json
import joblib
import numpy as np
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import (
    classification_report,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

def load_jsonl(path):
    texts, labels = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            text = str(row.get("text") or "").strip()
            if not text:
                continue
            entities = row.get("entities") or []
            row_labels = sorted({
                str(entity.get("label", "")).strip()
                for entity in entities
                if entity.get("label")
            })
            texts.append(text)
            labels.append(row_labels)
    return texts, labels

train_path = os.path.join(DATA_DIR, "train.jsonl")
test_path = os.path.join(DATA_DIR, "test.jsonl")
validation_path = os.path.join(DATA_DIR, "validation.jsonl")

for path in [train_path, test_path, validation_path]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing dataset file: {path}")

print("Loading supplied JSONL splits...")
X_train_text, y_train_labels = load_jsonl(train_path)
X_test_text, y_test_labels = load_jsonl(test_path)
X_val_text, y_val_labels = load_jsonl(validation_path)

# Keep the label vocabulary learned from training data only.
label_counts = Counter(label for row in y_train_labels for label in row)
classes = sorted(label for label, count in label_counts.items() if count >= 2)

if not classes:
    raise ValueError("No usable entity labels found in train.jsonl")

# Labels not seen during training cannot be predicted.
def keep_known(labels):
    return [[label for label in row if label in classes] for row in labels]

y_train_labels = keep_known(y_train_labels)
y_test_labels = keep_known(y_test_labels)
y_val_labels = keep_known(y_val_labels)

mlb = MultiLabelBinarizer(classes=classes)
Y_train = mlb.fit_transform(y_train_labels)
Y_test = mlb.transform(y_test_labels)
Y_val = mlb.transform(y_val_labels)

print(f"Train records: {len(X_train_text)}")
print(f"Test records: {len(X_test_text)}")
print(f"Validation records: {len(X_val_text)}")
print(f"Entity categories: {len(classes)}")
print("Categories:", ", ".join(classes))

# Combine word-level and character-level TF-IDF features.
features = FeatureUnion([
    ("word_tfidf", TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        max_features=50000,
        sublinear_tf=True,
        min_df=2,
        max_df=0.98
    )),
    ("char_tfidf", TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=50000,
        sublinear_tf=True,
        min_df=2
    ))
])

print("Building TF-IDF features...")
X_train = features.fit_transform(X_train_text)
X_test = features.transform(X_test_text)
X_val = features.transform(X_val_text)

print("Training One-vs-Rest Logistic Regression...")
classifier = OneVsRestClassifier(
    LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        solver="liblinear"
    ),
    n_jobs=1
)
classifier.fit(X_train, Y_train)

# Evaluate on the supplied test split. The validation split is also reported separately.
def evaluate(name, X, Y):
    probabilities = classifier.predict_proba(X)
    predictions = (probabilities >= 0.35).astype(int)
    report = classification_report(
        Y, predictions,
        target_names=classes,
        zero_division=0
    )
    summary = (
        f"\n===== {name} =====\n"
        f"Micro F1: {f1_score(Y, predictions, average='micro', zero_division=0):.4f}\n"
        f"Macro F1: {f1_score(Y, predictions, average='macro', zero_division=0):.4f}\n"
        f"Micro Precision: {precision_score(Y, predictions, average='micro', zero_division=0):.4f}\n"
        f"Micro Recall: {recall_score(Y, predictions, average='micro', zero_division=0):.4f}\n"
        f"Hamming Loss: {hamming_loss(Y, predictions):.4f}\n\n"
        f"{report}\n"
    )
    print(summary)
    return summary

test_summary = evaluate("TEST SET", X_test, Y_test)
validation_summary = evaluate("VALIDATION SET", X_val, Y_val)

with open(os.path.join(REPORT_DIR, "evaluation_report.txt"), "w", encoding="utf-8") as f:
    f.write("Cyber Threat Intelligence - Multi-label Text Classification\n")
    f.write("Decision threshold: 0.35\n")
    f.write(test_summary)
    f.write(validation_summary)

model_bundle = {
    "vectorizer": features,
    "classifier": classifier,
    "classes": classes,
    "threshold": 0.35
}
model_path = os.path.join(MODEL_DIR, "cti_multilabel_model.joblib")
joblib.dump(model_bundle, model_path)

print("\nTraining completed.")
print("Saved model:", model_path)
print("Saved report:", os.path.join(REPORT_DIR, "evaluation_report.txt"))
