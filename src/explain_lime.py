from lime.lime_text import LimeTextExplainer
import numpy as np

def lime_explain_text(pipe, text: str, num_features: int = 10, num_samples: int = 2000):
    """
    Builds two LIME explanations: one for class +1 (valid) and one for class -1 (non-valid).
    This avoids missing-label issues on short/low-signal inputs.
    """

    class_names = ["non-valid (-1)", "valid (+1)"]

    # LIME expects probabilities for classes in a fixed order [class0, class1]
    # We'll map: class0 -> -1, class1 -> +1
    def predict_proba(texts):
        proba_pos = pipe.predict_proba(texts)[:, 1]  # P(+1)
        proba_neg = 1.0 - proba_pos                  # P(-1)
        return np.vstack([proba_neg, proba_pos]).T   # [P(-1), P(+1)]

    explainer = LimeTextExplainer(class_names=class_names)

    # Build one explanation per label (more stable, avoids KeyError)
    exp_valid = explainer.explain_instance(
        text_instance=text,
        classifier_fn=predict_proba,
        num_features=num_features,
        num_samples=num_samples,
        labels=(1,)
    )

    exp_nonvalid = explainer.explain_instance(
        text_instance=text,
        classifier_fn=predict_proba,
        num_features=num_features,
        num_samples=num_samples,
        labels=(0,)
    )

    probs = predict_proba([text])[0]

    return {
        "input_text": text,
        "proba_non_valid(-1)": float(probs[0]),
        "proba_valid(+1)": float(probs[1]),
        "lime_weights_for_valid(+1)": exp_valid.as_list(label=1),
        "lime_weights_for_non_valid(-1)": exp_nonvalid.as_list(label=0),
        "note": (
            "If some weights look near-zero or sparse, the text may be too short "
            "or contains too few informative tokens for stable explanations."
        )
    }