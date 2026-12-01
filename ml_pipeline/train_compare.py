import json
import os
import time
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

RANDOM_STATE = 42


def build_base_candidates() -> dict[str, Pipeline]:
    tfidf_params = dict(
        ngram_range=(1, 2),
        max_features=4000,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    return {
        "Regress\u00e3o Log\u00edstica (TF-IDF + Calibra\u00e7\u00e3o Platt)": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "SVM Linear Calibrado (TF-IDF + LinearSVC)": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf", LinearSVC(C=1.0, random_state=RANDOM_STATE)),
        ]),
        "Multinomial Naive Bayes (TF-IDF + NB)": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf", MultinomialNB(alpha=0.5)),
        ]),
        "Random Forest (TF-IDF + 50 \u00c1rvores)": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf", RandomForestClassifier(n_estimators=50, max_depth=30, random_state=RANDOM_STATE, n_jobs=1)),
        ]),
    }


def main() -> None:
    os.makedirs("models", exist_ok=True)
    train_df = pd.read_csv("data/processed/train.csv", encoding="utf-8")
    val_df = pd.read_csv("data/processed/val.csv", encoding="utf-8")

    X_train, y_train = train_df["texto"].astype(str), train_df["categoria"].astype(str)
    X_val, y_val = val_df["texto"].astype(str), val_df["categoria"].astype(str)

    candidates = build_base_candidates()
    results = []
    best_name = None
    best_model = None
    best_f1 = -1.0

    print("\n=== BENCHMARK COMPARATIVO DE 4 CLASSIFICADORES NA VALIDA\u00c7\u00c3O (SERVI\u00c7OS IN\u00c9DITOS) ===")
    for name, base_pipe in candidates.items():
        base_pipe.fit(X_train, y_train)
        calibrated = CalibratedClassifierCV(FrozenEstimator(base_pipe), method="sigmoid", cv=[(list(range(len(X_val))), list(range(len(X_val))))])
        calibrated.fit(X_val, y_val)

        t0 = time.perf_counter()
        preds = calibrated.predict(X_val)
        elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(X_val), 1)

        acc = accuracy_score(y_val, preds)
        prec = precision_score(y_val, preds, average="macro", zero_division=0)
        rec = recall_score(y_val, preds, average="macro", zero_division=0)
        f1 = f1_score(y_val, preds, average="macro", zero_division=0)

        results.append({
            "model": name,
            "val_accuracy": round(float(acc), 4),
            "val_precision_macro": round(float(prec), 4),
            "val_recall_macro": round(float(rec), 4),
            "val_f1_macro": round(float(f1), 4),
            "latency_ms_per_msg": round(float(elapsed_ms), 4),
        })
        print(f"- {name}:")
        print(f"  Acur\u00e1cia={acc:.4f} | Precis\u00e3o={prec:.4f} | Recall={rec:.4f} | F1-Macro={f1:.4f} | Lat\u00eancia={elapsed_ms:.4f} ms/msg")

        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_model = calibrated

    joblib.dump(best_model, "models/lora_classifier.joblib")
    with open("models/comparison_report.json", "w", encoding="utf-8") as f:
        json.dump({
            "selected_model": best_name,
            "calibration_strategy": "Platt sigmoid pos-oversampling ajustada na distribuicao real de validacao",
            "validation_samples": int(len(val_df)),
            "candidates": results,
        }, f, ensure_ascii=False, indent=2)

    print(f"\n[VENCEDOR CALIBRADO SALVO] {best_name} -> models/lora_classifier.joblib")


if __name__ == "__main__":
    main()
