"""Tests for the sentiment model core (run with: pytest)."""
import os

from model import SentimentModel


def test_train_and_predict_positive():
    model = SentimentModel.train()
    result = model.predict("I loved it, absolutely fantastic and wonderful")
    assert result["label"] == "positive"
    assert 0.5 <= result["confidence"] <= 1.0


def test_predict_negative():
    model = SentimentModel.train()
    result = model.predict("terrible awful waste of money, I hated it")
    assert result["label"] == "negative"


def test_probabilities_sane():
    model = SentimentModel.train()
    r = model.predict("great value")
    assert 0.0 <= r["positive_probability"] <= 1.0


def test_cv_accuracy_reasonable():
    model = SentimentModel.train()
    assert model.cv_accuracy() >= 0.5


def test_save_and_load(tmp_path):
    path = str(tmp_path / "m.joblib")
    SentimentModel.train().save(path)
    assert os.path.exists(path)
    loaded = SentimentModel.load(path)
    assert loaded.predict("wonderful")["label"] == "positive"
