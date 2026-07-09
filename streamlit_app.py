"""Streamlit UI for the sentiment model.

Run with:  streamlit run streamlit_app.py
The heavy lifting lives in model.py, so the app stays thin and the logic is testable.
"""
import streamlit as st

from model import SentimentModel

st.set_page_config(page_title="Sentiment Analyzer", page_icon="💬")


@st.cache_resource
def get_model() -> SentimentModel:
    return SentimentModel.load_or_train()


def main() -> None:
    st.title("💬 Sentiment Analyzer")
    st.caption("TF-IDF + Logistic Regression. Type a sentence and see the prediction.")

    model = get_model()

    text = st.text_area("Enter text to analyze", "I really loved this product!")
    if st.button("Analyze", type="primary"):
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            result = model.predict(text)
            label = result["label"]
            conf = result["confidence"]
            if label == "positive":
                st.success(f"Positive  ·  {conf:.0%} confidence")
            else:
                st.error(f"Negative  ·  {conf:.0%} confidence")
            st.progress(result["positive_probability"],
                        text=f"Positive probability: {result['positive_probability']:.0%}")

    with st.sidebar:
        st.header("About")
        st.write("A small end-to-end ML app: it trains a sentiment model, caches it, "
                 "and serves predictions interactively.")
        if st.button("Show cross-validated accuracy"):
            st.metric("CV accuracy", f"{model.cv_accuracy():.0%}")


if __name__ == "__main__":
    main()
