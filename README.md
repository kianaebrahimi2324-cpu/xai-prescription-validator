# XAI Prescription Validator (TF-IDF + Logistic Regression)

This repository contains a lightweight, reproducible NLP baseline for detecting **valid** vs **non-valid** prescription-like free text, with a strong focus on **explainability**. The goal is to keep the full workflow transparent and easy to audit: the model is a linear classifier trained on TF-IDF n-gram features, and every prediction can be explained using both **global** (what the model learns overall) and **local** (why this specific text was predicted this way) explanations.

The pipeline follows a simple logic: **text → TF-IDF features → Logistic Regression → probability of validity → explanation**. Global interpretability comes from inspecting the highest-weighted n-grams in the linear model. Local interpretability is provided through **LIME** (local surrogate explanation) and **SHAP** (feature attributions for linear models). In addition, the repository includes **threshold tuning** to move beyond a fixed 0.5 cutoff and choose a decision threshold that better matches real-world priorities (e.g., catching more non-valid prescriptions at the cost of more false alarms, or the opposite).

## How to run

Place the dataset files in `data/raw/` as:
- `valid_prescriptions.csv`
- `non_valid_prescriptions.csv`

Each CSV must contain a column named `Prescription Text`.

Create a virtual environment and install dependencies. On Windows (PowerShell): `python -m venv .venv` then `.\.venv\Scripts\Activate.ps1`. On Linux/macOS: `python -m venv .venv` then `source .venv/bin/activate`. Install packages with `python -m pip install -r requirements.txt`.

Train and export the model with:
- `python -m scripts.train_model`  
This prints evaluation metrics and saves the trained pipeline to `models/tfidf_logreg.joblib`.

Run explanations with:
- `python -m scripts.explain_text` (fast linear contribution breakdown)
- `python -m scripts.explain_lime` (local LIME explanation per input)
- `python -m scripts.explain_shap` (SHAP attributions for the linear model)

Tune the decision threshold on `P(valid)` with:
- `python -m scripts.tune_threshold`  
This generates `reports/threshold_tuning.txt` and `reports/threshold_table.csv` for a more professional evaluation workflow.

