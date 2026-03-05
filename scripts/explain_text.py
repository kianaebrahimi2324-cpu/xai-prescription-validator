import joblib
from src.explain import explain_one, top_features

if __name__ == "__main__":
    pipe = joblib.load("models/tfidf_logreg.joblib")

    text = input("Enter prescription text: ")
    result = explain_one(pipe, text, top_k=10)

    print("\nPrediction:", result["prediction"])
    print("Score:", result["score"])
    print("P(valid):", result["prob_valid(+1)"])

    print("\nTop positive contributors:")
    print(result["top_positive"].to_string(index=False))

    print("\nTop negative contributors:")
    print(result["top_negative"].to_string(index=False))

    pos, neg = top_features(pipe, top_k=15)
    print("\nTop global features for valid:")
    print(pos.to_string(index=False))
    print("\nTop global features for non-valid:")
    print(neg.to_string(index=False))