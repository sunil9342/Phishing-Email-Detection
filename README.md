# Phishing Email Detection Model

A beginner-friendly machine-learning project for the Thiranex Task 3 brief. It uses TF-IDF text features and Logistic Regression to classify email text as `phishing` or `safe`.

## Project contents

- `data/emails.csv` — small, illustrative starter dataset (50 labelled examples).
- `train_model.py` — trains the model, evaluates it on a held-out test split, and saves a confusion matrix and metrics.
- `app.py` — Streamlit interface for testing email text.
- `requirements.txt` — Python dependencies.
- `artifacts/` — generated model and evaluation outputs (created after training).

## 1. Requirements

- Python 3.9 or newer
- Internet connection for installing packages

## 2. Setup

Open a terminal in this project folder.

Windows:
```bash
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
```

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 3. Train and evaluate

```bash
python train_model.py
```

This creates:
- `artifacts/phishing_model.joblib`
- `artifacts/metrics.json`
- `artifacts/confusion_matrix.png`

The script prints accuracy and a classification report.

## 4. Launch the app

```bash
streamlit run app.py
```

A browser tab opens. Paste email text and click **Analyze email**.

## 5. Use a larger dataset (recommended)

The included CSV is only a small demonstration dataset so the project runs immediately. It is not representative of real-world email and should not be used to make security decisions. For a stronger academic evaluation, replace `data/emails.csv` with a larger, appropriately licensed and labelled dataset, keeping these exact column names:

| email_text | label |
|---|---|
| email subject and body | phishing |
| email subject and body | safe |

Use only data you are permitted to use. Remove personal information before training. Keep a separate test set where possible and avoid duplicate or near-duplicate emails across training and test data.

## 6. Screenshots for submission

After running the project, capture:
1. Terminal showing successful training and accuracy.
2. The confusion matrix image in `artifacts/confusion_matrix.png`.
3. The app showing a sample prediction.

## Important limitations

This is an educational text-classification demo. Real phishing detection also needs URL/domain reputation, sender authentication, attachment analysis, current threat intelligence, robust datasets, and careful testing. A `safe` prediction does not prove an email is safe. Do not open suspicious links or attachments based on this model's output.

## Troubleshooting

- **`python` is not recognized:** install Python and enable “Add Python to PATH”, then reopen the terminal.
- **Missing package:** activate the virtual environment and run `python -m pip install -r requirements.txt`.
- **Model not trained:** run `python train_model.py` before `streamlit run app.py`.
- **Dataset error:** ensure the CSV has `email_text` and `label` columns and labels are exactly `phishing` or `safe` (case-insensitive).
