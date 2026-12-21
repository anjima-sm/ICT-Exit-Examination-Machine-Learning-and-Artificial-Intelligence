import html
import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

folder = Path(__file__).parent
model = joblib.load(folder / "model.joblib")
vectorizer = joblib.load(folder / "tfidf.joblib")
metadata = joblib.load(folder / "metadata.joblib")

names = {0: "Not sarcastic", 1: "Sarcastic"}

def clean_text(text):
    text = html.unescape(str(text)).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def analyze(text):
    features = vectorizer.transform([clean_text(text)])
    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    probs = {
        int(label): float(prob)
        for label, prob in zip(model.classes_, probabilities)
    }
    return features, prediction, probs

st.set_page_config(page_title="Headline Sarcasm Classifier", page_icon="📰")
st.title("Headline Sarcasm Classifier")

page = st.sidebar.radio("Go to", ["Home", "Predict", "Explain", "About"])

if page == "Home":
    st.header("Project overview")
    st.write("Classifies news headlines as sarcastic or not sarcastic using TF-IDF and Logistic Regression.")

elif page == "Predict":
    st.header("Predict")
    headline = st.text_input("Enter a headline")
    if st.button("Predict"):
        if not headline.strip():
            st.warning("Enter a headline first.")
        else:
            _, prediction, probs = analyze(headline)
            st.subheader(names[prediction])
            st.metric("Confidence", f"{probs[prediction]:.1%}")
            st.write(f"Not sarcastic: {probs.get(0, 0):.1%}")
            st.write(f"Sarcastic: {probs.get(1, 0):.1%}")

elif page == "Explain":
    st.header("Top words influencing a prediction")
    headline = st.text_input("Enter a headline to explain")
    if st.button("Explain"):
        if not headline.strip():
            st.warning("Enter a headline first.")
        else:
            features, prediction, probs = analyze(headline)
            st.write(f"Prediction: **{names[prediction]}** ({probs[prediction]:.1%} confidence)")

            if not hasattr(model, "coef_"):
                st.error("This model does not provide coefficients for explanations.")
            else:
                classes = list(model.classes_)
                weights = model.coef_.ravel()
                if classes[1] != 1:
                    weights = -weights

                contributions = features.toarray().ravel() * weights
                direction = 1 if prediction == 1 else -1
                indices = [
                    i for i, value in enumerate(contributions)
                    if value * direction > 0
                ]
                indices = sorted(indices, key=lambda i: abs(contributions[i]), reverse=True)[:10]

                if not indices:
                    st.info("No words in this headline matched the model vocabulary.")
                else:
                    words = vectorizer.get_feature_names_out()
                    st.dataframe(pd.DataFrame({
                        "Word or phrase": [words[i] for i in indices],
                        "Contribution": [contributions[i] for i in indices],
                    }), hide_index=True)
                    st.caption("Contributions show model associations, not proof of causation.")

elif page == "About":
    st.header("Dataset and model")
    st.write("Model: Logistic Regression")
    st.write("Text representation: TF-IDF")
    st.write(f"Dataset rows: {metadata['rows']}")
    st.write("Class distribution (0 = not sarcastic, 1 = sarcastic):")
    st.json(metadata["class_distribution"])
