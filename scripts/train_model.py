from src.train import train_and_evaluate, TrainConfig

if __name__ == "__main__":
    cfg = TrainConfig(class_weight="balanced")  
    train_and_evaluate(
        valid_csv="data/raw/valid_prescriptions.csv",
        non_valid_csv="data/raw/non_valid_prescriptions.csv",
        model_out="models/tfidf_logreg.joblib",
        cfg=cfg
    )
    