# 💬 ML Sentiment Web App

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

> An end-to-end machine-learning web app: it **trains** a sentiment classifier, **persists** it, and **serves** live predictions through a clean Streamlit interface.

Part of [Hamza Naeem's AI portfolio](https://hamzanaeem627.com).

## ✨ Features

- **Full ML lifecycle** — train → save (`joblib`) → load → predict, not just a script.
- **Clean separation** — model logic in `model.py` (unit-tested), UI in `streamlit_app.py`.
- **Interactive UI** — type text, get a positive/negative label with a confidence bar.
- **Tested** — `pytest` suite covers training, prediction, persistence, and accuracy.

## 🚀 Quick start

```bash
git clone https://github.com/hamzanaeem627/ml-sentiment-webapp.git
cd ml-sentiment-webapp
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).

## 🧠 Use the model directly (no UI)

```python
from model import SentimentModel

model = SentimentModel.load_or_train()
print(model.predict("I absolutely loved this"))
# {'label': 'positive', 'confidence': 0.78, 'positive_probability': 0.78}
```

## 🧪 Tests

```bash
pytest
```

## 🗂️ Structure

```
model.py          # TF-IDF + Logistic Regression pipeline (train/save/load/predict)
streamlit_app.py  # thin Streamlit UI
test_model.py     # pytest suite
```

## 🔧 Extending

Swap `SEED_DATA` in `model.py` for your own labeled dataset (list of
`(text, label)` where `1 = positive`, `0 = negative`) to train on real data.

## 👤 About

Built by **Hamza Naeem** — AI Engineer.
[Portfolio](https://hamzanaeem627.com) · [LinkedIn](https://www.linkedin.com/in/hamzanaeem627/) · [GitHub](https://github.com/hamzanaeem627)

## 📄 License

MIT
