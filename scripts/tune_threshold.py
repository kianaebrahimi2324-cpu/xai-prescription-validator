from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score
)

from src.train import load_data, build_pipeline, TrainConfig

def ensure_reports_dir():
    Path("reports").mkdir(parents=True, exist_ok=True)

def main():
    ensure_reports_dir()

    cfg = TrainConfig(class_weight="balanced") 
    X, y = load_data(
        valid_csv="data/raw/valid_prescriptions.csv",
        non_valid_csv="data/raw/non_valid_prescriptions.csv",
        text_col="Prescription Text"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.random_state, stratify=y
    )

    pipe = build_pipeline(cfg)
    pipe.fit(X_train, y_train)

    # probability for class +1 (valid)
    proba_valid = pipe.predict_proba(X_test)[:, 1]

    # We tune threshold to catch NON-VALID (-1) better:
    # decide "valid" if proba_valid >= thr else "non-valid"
    thresholds = np.linspace(0.05, 0.95, 181)

    best = None
    rows = []

    for thr in thresholds:
        y_pred = np.where(proba_valid >= thr, 1.0, -1.0)

        # Focus metric: F1 for NON-VALID (-1)
        # Convert labels to {0,1} for f1_score convenience: non-valid as 1
        y_true_nonvalid = (y_test == -1.0).astype(int)
        y_pred_nonvalid = (y_pred == -1.0).astype(int)

        f1_nonvalid = f1_score(y_true_nonvalid, y_pred_nonvalid)

        # also track non-valid recall/precision
        # confusion matrix for non-valid as positive class:
        tn, fp, fn, tp = confusion_matrix(y_true_nonvalid, y_pred_nonvalid).ravel()
        precision_nonvalid = tp / (tp + fp + 1e-12)
        recall_nonvalid = tp / (tp + fn + 1e-12)

        rows.append((thr, f1_nonvalid, precision_nonvalid, recall_nonvalid))

        if best is None or f1_nonvalid > best[1]:
            best = (thr, f1_nonvalid, precision_nonvalid, recall_nonvalid)

    best_thr, best_f1, best_prec, best_rec = best

    # Final report at best threshold
    y_pred_best = np.where(proba_valid >= best_thr, 1.0, -1.0)

    report = classification_report(y_test, y_pred_best, digits=4)
    cm = confusion_matrix(y_test, y_pred_best)

    # Save a compact txt report
    out_path = Path("reports/threshold_tuning.txt")
    with out_path.open("w", encoding="utf-8") as f:
        f.write("Threshold tuning (decision: valid if P(valid)>=thr else non-valid)\n")
        f.write(f"Best threshold: {best_thr:.3f}\n")
        f.write(f"Best NON-VALID(-1) F1: {best_f1:.4f}\n")
        f.write(f"At best thr -> NON-VALID precision: {best_prec:.4f}, recall: {best_rec:.4f}\n\n")
        f.write("Classification report at best threshold:\n")
        f.write(report + "\n")
        f.write("\nConfusion matrix (rows=true, cols=pred) with labels [-1, +1]:\n")
        f.write(str(cm) + "\n")

    # Save a CSV-like table (easy to inspect)
    out_path2 = Path("reports/threshold_table.csv")
    with out_path2.open("w", encoding="utf-8") as f:
        f.write("threshold,f1_nonvalid,precision_nonvalid,recall_nonvalid\n")
        for thr, f1n, pn, rn in rows:
            f.write(f"{thr:.3f},{f1n:.6f},{pn:.6f},{rn:.6f}\n")

    print(f"Saved: {out_path}")
    print(f"Saved: {out_path2}")
    print(f"Best threshold = {best_thr:.3f} | non-valid F1={best_f1:.4f} | P={best_prec:.4f} | R={best_rec:.4f}")

if __name__ == "__main__":
    main()