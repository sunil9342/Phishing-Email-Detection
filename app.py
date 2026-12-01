"""Simple Streamlit interface for the phishing email detector."""
from pathlib import Path
import joblib
import streamlit as st
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "phishing_model.joblib"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"

st.set_page_config(page_title="Phishing Email Detector", page_icon="🛡️")
st.title("🛡️ Phishing Email Detection")
st.write("Paste email text to receive an educational model prediction.")

if not MODEL_PATH.exists():
    st.warning("The model has not been trained yet. Run `python train_model.py` in your terminal.")
    st.stop()

model = joblib.load(MODEL_PATH)
email_text = st.text_area("Email content", height=180, placeholder="Paste the email subject and body here...")
if st.button("Analyze email", type="primary"):
    if not email_text.strip():
        st.error("Please enter some email text.")
    else:
        prediction = model.predict([email_text])[0]
        probabilities = model.predict_proba([email_text])[0]
        classes = list(model.classes_)
        confidence = float(probabilities[classes.index(prediction)])
        if prediction == "phishing":
            st.error(f"Model prediction: PHISHING (confidence: {confidence:.1%})")
        else:
            st.success(f"Model prediction: SAFE (confidence: {confidence:.1%})")
        st.caption("This is a machine-learning estimate, not a security guarantee. Do not click suspicious links or share credentials.")

st.divider()
st.subheader("Model evaluation")
if METRICS_PATH.exists():
    import json
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    st.metric("Held-out test accuracy", f"{metrics['accuracy']:.1%}")
    st.caption(f"Training rows: {metrics['training_rows']} · Test rows: {metrics['test_rows']}")
    matrix = ROOT / "artifacts" / "confusion_matrix.png"
    if matrix.exists():
        st.image(str(matrix), caption="Confusion matrix from the held-out test split")
else:
    st.info("Run the training script to generate evaluation metrics.")
