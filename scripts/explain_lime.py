import joblib
from src.explain_lime import lime_explain_text

THR = 0.35 

if __name__ == "__main__":
    pipe = joblib.load("models/tfidf_logreg.joblib")

    text = input("Enter prescription text: ")
    out = lime_explain_text(pipe, text, num_features=12, num_samples=2500)

    print("\nP(non-valid -1):", out["proba_non_valid(-1)"])
    print("P(valid +1):", out["proba_valid(+1)"])

    pred = +1 if out["proba_valid(+1)"] >= THR else -1
    print(f"\nDecision with threshold={THR}: {pred}  ( +1=valid , -1=non-valid )")

    print("\nLIME weights toward VALID (+1):")
    for f, w in out["lime_weights_for_valid(+1)"]:
        print(f"{w:+.4f}\t{f}")

    print("\nLIME weights toward NON-VALID (-1):")
    for f, w in out["lime_weights_for_non_valid(-1)"]:
        print(f"{w:+.4f}\t{f}")