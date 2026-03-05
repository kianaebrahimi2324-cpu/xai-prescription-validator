import numpy as np
import shap

def shap_explain_text(pipe, text: str, background_texts: list[str], top_k: int = 15):
    tfidf = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]

    X_bg = tfidf.transform(background_texts)
    X = tfidf.transform([text])

    explainer = shap.LinearExplainer(clf, X_bg, feature_perturbation="interventional")
    shap_values = explainer.shap_values(X)

    feature_names = np.array(tfidf.get_feature_names_out())
    x_row = X.toarray().ravel()
    sv_row = np.array(shap_values).ravel()

    idx = np.where(x_row != 0)[0]
    feats = feature_names[idx]
    vals = sv_row[idx]

    pos_pairs = [(f, v) for f, v in zip(feats, vals) if v > 0]
    neg_pairs = [(f, v) for f, v in zip(feats, vals) if v < 0]

    top_positive = sorted(pos_pairs, key=lambda x: x[1], reverse=True)[:top_k]
    top_negative = sorted(neg_pairs, key=lambda x: x[1])[:top_k]  # most negative

    return {
        "expected_value": float(np.array(explainer.expected_value).item()),
        "top_positive": top_positive,
        "top_negative": top_negative
    }