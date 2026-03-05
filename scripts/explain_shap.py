import joblib
import pandas as pd
from src.train import load_data
from src.explain_shap import shap_explain_text

if __name__ == "__main__":
    pipe = joblib.load("models/tfidf_logreg.joblib")

   
    X_all, _ = load_data(
        valid_csv="data/raw/valid_prescriptions.csv",
        non_valid_csv="data/raw/non_valid_prescriptions.csv",
        text_col="Prescription Text"
    )
    background = X_all[:200] 

    text = input("Enter prescription text: ")
    out = shap_explain_text(pipe, text, background_texts=background, top_k=12)

    print("\nExpected value:", out["expected_value"])

    print("\nTop POSITIVE (toward +1):")
    for f, v in out["top_positive"]:
        print(f"{v:+.4f}\t{f}")

    print("\nTop NEGATIVE (toward -1):")
    for f, v in out["top_negative"]:
        print(f"{v:+.4f}\t{f}")