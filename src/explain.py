import numpy as np
import pandas as pd

def sigmoid(z: float) -> float:
    return 1 / (1 + np.exp(-z))

def top_features(pipe, top_k: int = 20):
    tfidf = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]

    feature_names = np.array(tfidf.get_feature_names_out())
    weights = clf.coef_[0]

    top_pos = np.argsort(weights)[-top_k:][::-1]
    top_neg = np.argsort(weights)[:top_k]

    return (
        pd.DataFrame({"feature": feature_names[top_pos], "weight": weights[top_pos]}),
        pd.DataFrame({"feature": feature_names[top_neg], "weight": weights[top_neg]})
    )

def explain_one(pipe, text: str, top_k: int = 10):
    tfidf = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    feature_names = np.array(tfidf.get_feature_names_out())
    weights = clf.coef_[0]

    x = tfidf.transform([text])
    score = clf.decision_function(x)[0]
    pred = clf.predict(x)[0]

    x_dense = x.toarray().ravel()
    idx = np.where(x_dense != 0)[0]
    contrib = x_dense[idx] * weights[idx]

    df = pd.DataFrame({
        "feature": feature_names[idx],
        "tfidf": x_dense[idx],
        "weight": weights[idx],
        "contribution": contrib
    }).sort_values("contribution", ascending=False)

    top_pos = df.head(top_k)
    top_neg = df.tail(top_k).sort_values("contribution")

    return {
        "prediction": float(pred),
        "score": float(score),
        "prob_valid(+1)": float(sigmoid(score)),
        "top_positive": top_pos,
        "top_negative": top_neg
    }