from dataclasses import dataclass
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib

from .preprocessing import preprocess_keep_numbers

@dataclass
class TrainConfig:
    test_size: float = 0.2
    random_state: int = 42
    max_features: int = 10000
    ngram_range: tuple = (1, 2)
    class_weight: str | None = None 

def load_data(valid_csv: str, non_valid_csv: str, text_col: str = "Prescription Text"):
    df_valid = pd.read_csv(valid_csv)
    df_nonvalid = pd.read_csv(non_valid_csv)

    x_valid = df_valid[text_col].astype(str).tolist()
    x_nonvalid = df_nonvalid[text_col].astype(str).tolist()

    y_valid = np.ones(len(x_valid))
    y_nonvalid = np.full(len(x_nonvalid), -1.0)

    X = x_valid + x_nonvalid
    y = np.concatenate([y_valid, y_nonvalid])
    return X, y

def build_pipeline(cfg: TrainConfig) -> Pipeline:
    return Pipeline(steps=[
        ("tfidf", TfidfVectorizer(
            preprocessor=preprocess_keep_numbers,
            max_features=cfg.max_features,
            stop_words="english",
            ngram_range=cfg.ngram_range
        )),
        ("clf", LogisticRegression(
            max_iter=2000,
            class_weight=cfg.class_weight,
            random_state=cfg.random_state
        ))
    ])

def train_and_evaluate(valid_csv: str, non_valid_csv: str, model_out: str, cfg: TrainConfig):
    X, y = load_data(valid_csv, non_valid_csv)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=y
    )

    pipe = build_pipeline(cfg)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    joblib.dump(pipe, model_out)
    return pipe