"""Train and evaluate the phishing email text classifier."""
from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "emails.csv"
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "phishing_model.joblib"
MATRIX_PATH = ARTIFACTS / "confusion_matrix.png"
METRICS_PATH = ARTIFACTS / "metrics.json"

def main():
    ARTIFACTS.mkdir(exist_ok=True)
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    required = {"email_text", "label"}
    if not required.issubset(df.columns):
        raise ValueError("CSV must contain 'email_text' and 'label' columns.")
    df = df.dropna(subset=["email_text", "label"]).copy()
    df["email_text"] = df["email_text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df = df[df["label"].isin(["safe", "phishing"])]
    if df["label"].nunique() != 2 or len(df) < 10:
        raise ValueError("Need at least 10 labelled rows and both safe and phishing labels.")

    X_train, X_test, y_train, y_test = train_test_split(
        df["email_text"], df["label"], test_size=0.25,
        random_state=42, stratify=df["label"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True,
                                  strip_accents="unicode", max_features=12000)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    joblib.dump(model, MODEL_PATH)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    metrics = {
        "accuracy": round(float(accuracy), 4),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "labels": ["phishing", "safe"],
        "classification_report": report,
        "note": "Educational starter dataset; evaluation results are not evidence of real-world security performance."
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=["phishing", "safe"],
        display_labels=["Phishing", "Safe"], cmap="Blues", values_format="d"
    )
    plt.title("Phishing Email Detection – Confusion Matrix")
    plt.tight_layout()
    plt.savefig(MATRIX_PATH, dpi=160)
    plt.close()

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Accuracy on held-out sample: {accuracy:.2%}")
    print(f"Metrics saved to: {METRICS_PATH}")
    print(f"Confusion matrix saved to: {MATRIX_PATH}")
    print("\n", classification_report(y_test, predictions, zero_division=0))

if __name__ == "__main__":
    main()
