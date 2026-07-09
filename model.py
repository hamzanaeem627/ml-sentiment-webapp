"""Sentiment model: train, persist, and predict.

Kept independent of the Streamlit UI so it is unit-testable and reusable. The
model is a TF-IDF + Logistic Regression pipeline trained on a small built-in
dataset (extend `SEED_DATA` or pass your own).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

MODEL_PATH = "sentiment_model.joblib"

# Small seed dataset (label: 1 = positive, 0 = negative).
SEED_DATA: list[tuple[str, int]] = [
    ("I absolutely loved this, it was fantastic", 1),
    ("Best purchase I have made all year", 1),
    ("Amazing quality and great value", 1),
    ("This made me so happy, highly recommend", 1),
    ("Wonderful experience from start to finish", 1),
    ("Exceeded my expectations, brilliant", 1),
    ("Terrible, a complete waste of money", 0),
    ("I hated it, awful quality", 0),
    ("Worst experience ever, do not buy", 0),
    ("Broke after one day, very disappointing", 0),
    ("Poorly made and overpriced", 0),
    ("Regret this purchase, totally useless", 0),
    ("Fantastic value and works perfectly", 1),
    ("So pleased, it works great and looks lovely", 1),
    ("Excellent build quality, very happy", 1),
    ("Delightful and easy to use, love it", 1),
    ("Superb service and a great product", 1),
    ("Really impressed, would buy again", 1),
    ("Cheap feeling and stopped working fast", 0),
    ("Disappointing quality, not worth it", 0),
    ("Horrible, arrived damaged and useless", 0),
    ("Frustrating to use and badly designed", 0),
    ("Money wasted, terrible from day one", 0),
    ("Awful, I want a refund immediately", 0),
]


@dataclass
class SentimentModel:
    pipeline: Pipeline

    @classmethod
    def train(cls, data: list[tuple[str, int]] | None = None) -> "SentimentModel":
        data = data or SEED_DATA
        texts = [t for t, _ in data]
        labels = [y for _, y in data]
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000)),
        ])
        pipe.fit(texts, labels)
        return cls(pipe)

    def predict(self, text: str) -> dict:
        """Return label + confidence for a single text."""
        proba = self.pipeline.predict_proba([text])[0]
        label_idx = int(proba.argmax())
        classes = list(self.pipeline.classes_)
        pos_idx = classes.index(1) if 1 in classes else 1
        return {
            "label": "positive" if classes[label_idx] == 1 else "negative",
            "confidence": float(proba[label_idx]),
            "positive_probability": float(proba[pos_idx]),
        }

    def cv_accuracy(self, data: list[tuple[str, int]] | None = None) -> float:
        data = data or SEED_DATA
        texts = [t for t, _ in data]
        labels = [y for _, y in data]
        scores = cross_val_score(self.pipeline, texts, labels, cv=3)
        return float(scores.mean())

    def save(self, path: str = MODEL_PATH) -> str:
        joblib.dump(self.pipeline, path)
        return path

    @classmethod
    def load(cls, path: str = MODEL_PATH) -> "SentimentModel":
        return cls(joblib.load(path))

    @classmethod
    def load_or_train(cls, path: str = MODEL_PATH) -> "SentimentModel":
        if os.path.exists(path):
            return cls.load(path)
        model = cls.train()
        model.save(path)
        return model
