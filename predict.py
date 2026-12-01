"""Command-line prediction utility."""
from pathlib import Path
import joblib

MODEL = Path(__file__).resolve().parent / "artifacts" / "phishing_model.joblib"
if not MODEL.exists():
    raise SystemExit("Model not found. Run: python train_model.py")

model = joblib.load(MODEL)
print("Paste email text, then press Enter:")
text = input("> ").strip()
if not text:
    raise SystemExit("No email text provided.")
label = model.predict([text])[0]
proba = model.predict_proba([text])[0]
confidence = float(proba[list(model.classes_).index(label)])
print(f"Prediction: {label.upper()} (model confidence: {confidence:.1%})")
print("Educational estimate only; verify suspicious emails independently.")
