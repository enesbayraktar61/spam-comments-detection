import os
import joblib
import numpy as np
import streamlit as st

# Page config
st.set_page_config(page_title="spam_comments_detection", layout="centered")

st.title("spam_comments_detection")
st.write("Paste a comment below to predict whether it is **Spam** or **Not Spam**.")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "spam_comments_logreg_pipeline.joblib")

# Load model pipeline (TF-IDF + Logistic Regression)
model = joblib.load(MODEL_PATH)

st.subheader("Comment Input")

comment = st.text_area("Enter a comment", height=150, placeholder="Type or paste a comment here...")

if st.button("Predict"):
    if comment.strip() == "":
        st.warning("Please enter a comment first.")
    else:
        pred = int(model.predict([comment])[0])

        proba_text = ""
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba([comment])[0]
            # Class 1 is spam, class 0 is not spam
            proba_not_spam = float(proba[0])
            proba_spam = float(proba[1])
            proba_text = f"\n\n**Probability (Spam):** {proba_spam:.3f}  \n**Probability (Not Spam):** {proba_not_spam:.3f}"

        if pred == 1:
            st.error("Prediction: **Spam (1)**" + proba_text)
        else:
            st.success("Prediction: **Not Spam (0)**" + proba_text)

st.caption("Model: TF-IDF + Logistic Regression saved as a single sklearn Pipeline.")
