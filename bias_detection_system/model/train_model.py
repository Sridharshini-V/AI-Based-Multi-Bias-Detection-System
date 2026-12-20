"""
AI-Based Multi-Bias Detection System Using NLP, BERT and Machine Learning
Module: model/train_model.py

Description:
    Trains a multi-label classification pipeline for 11 bias categories:
    - Gender Bias
    - Age Bias
    - Racial Bias
    - Religious Bias
    - Disability Bias
    - Nationality Bias
    - Social Class Bias
    - Educational Bias
    - Appearance Bias
    - Occupational Bias
    - No Bias

Architecture:
    1. NLP Tokenization: Pretrained BERT Tokenizer ('bert-base-uncased') from Hugging Face
    2. Feature Extraction: scikit-learn TF-IDF with BERT subword n-grams (1, 2)
    3. Classification: scikit-learn MultiOutputClassifier with balanced Logistic Regression
"""

import os
import sys
import json
import time
import pandas as pd
import numpy as np
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from transformers import BertTokenizer

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "bias_dataset.csv")
WEIGHTS_DIR = os.path.join(BASE_DIR, "model", "saved_weights")
MODEL_FILE = os.path.join(WEIGHTS_DIR, "multi_bias_model.joblib")
METADATA_FILE = os.path.join(WEIGHTS_DIR, "model_metadata.json")

# The 11 required bias categories
SUPPORTED_CATEGORIES = [
    "Gender Bias",
    "Age Bias",
    "Racial Bias",
    "Religious Bias",
    "Disability Bias",
    "Nationality Bias",
    "Social Class Bias",
    "Educational Bias",
    "Appearance Bias",
    "Occupational Bias",
    "No Bias"
]

print("[*] Initializing Hugging Face pretrained BERT tokenizer ('bert-base-uncased')...")
try:
    bert_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    print("[OK] Hugging Face BERT Tokenizer loaded successfully.")
except Exception as e:
    print(f"[!] Warning loading BERT tokenizer ({e}). Using fallback tokenizer.")
    bert_tokenizer = None


def tokenize_with_bert(text: str) -> str:
    """
    Subword tokenization helper using Hugging Face BERT Tokenizer.
    Converts text to space-separated BERT WordPiece tokens.
    """
    if bert_tokenizer is not None:
        try:
            tokens = bert_tokenizer.tokenize(str(text).lower())
            if tokens:
                return " ".join(tokens)
        except Exception:
            pass
    import re
    return " ".join(re.findall(r'\b\w+\b', str(text).lower()))


def load_dataset(csv_path: str = DATA_PATH):
    """Load and parse multi-bias dataset from CSV."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"[OK] Loaded {len(df)} samples from {os.path.basename(csv_path)}.")

    def parse_labels(raw):
        if pd.isna(raw):
            return ["No Bias"]
        items = [i.strip() for i in str(raw).split(",") if i.strip()]
        filtered = [i for i in items if i in SUPPORTED_CATEGORIES]
        return filtered if filtered else ["No Bias"]

    df["label_list"] = df["labels"].apply(parse_labels)
    return df


def train_model():
    """Train the multi-label bias classifier and serialize the trained pipeline."""
    print("=" * 65)
    print("  AI-Based Multi-Bias Detection Model Training (BERT + NLP + ML)  ")
    print("=" * 65)

    start_time = time.time()
    df = load_dataset(DATA_PATH)

    # 1. MultiLabel Binarization for the 11 categories
    mlb = MultiLabelBinarizer(classes=SUPPORTED_CATEGORIES)
    Y = mlb.fit_transform(df["label_list"])

    print(f"[*] Distribution across {len(SUPPORTED_CATEGORIES)} Categories:")
    for idx, cat in enumerate(SUPPORTED_CATEGORIES, 1):
        count = sum(1 for labels in df["label_list"] if cat in labels)
        print(f"    {idx:2d}. {cat:<22} : {count:2d} samples")

    # 2. Tokenize text using BERT WordPiece tokenizer
    print("[*] Extracting BERT subword features...")
    X_tokenized = [tokenize_with_bert(t) for t in df["text"]]

    # 3. Build scikit-learn Pipeline
    print("[*] Constructing Pipeline: TfidfVectorizer + MultiOutputClassifier...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1
    )

    base_clf = LogisticRegression(
        C=8.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    )
    multi_clf = MultiOutputClassifier(base_clf)

    pipeline = Pipeline([
        ("tfidf", vectorizer),
        ("clf", multi_clf)
    ])

    # 4. Train the Pipeline
    print("[*] Training multi-label classifier on multi-bias dataset...")
    pipeline.fit(X_tokenized, Y)

    # 5. Save model bundle
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "classes": list(mlb.classes_),
        "categories": SUPPORTED_CATEGORIES,
        "trained_samples": len(df),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    joblib.dump(bundle, MODEL_FILE)
    print(f"[OK] Trained model bundle saved to: {MODEL_FILE}")

    # 6. Save metadata
    metadata = {
        "model_name": "Multi-Bias Multi-Label Detection Pipeline",
        "framework": "Hugging Face Transformers (BERT) + scikit-learn",
        "supported_categories": SUPPORTED_CATEGORIES,
        "total_categories": len(SUPPORTED_CATEGORIES),
        "training_samples": len(df),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_file": os.path.basename(MODEL_FILE)
    }
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"[OK] Model metadata saved to: {METADATA_FILE}")

    duration = time.time() - start_time
    print(f"[OK] Training finished in {duration:.2f} seconds!")

    # Self-test on unseen validation inputs
    test_inputs = [
        "Workers with disabilities slow down team velocity and cost too much money.",
        "The software architecture handles distributed stream processing efficiently."
    ]

    print("\n[*] Self-test on sample sentences:")
    for test in test_inputs:
        tok_test = tokenize_with_bert(test)
        proba_list = pipeline.predict_proba([tok_test])
        probs = {c: round(float(p[0][1]) * 100, 1) for c, p in zip(SUPPORTED_CATEGORIES, proba_list)}
        top = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:2]
        print(f"    Text: \"{test[:50]}...\"")
        print(f"    Top Predictions: {top}")

    print("=" * 65)
    return bundle


if __name__ == "__main__":
    train_model()
