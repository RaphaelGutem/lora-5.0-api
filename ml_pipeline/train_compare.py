import json
import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

RANDOM_STATE = 42


def evaluate_model(name: str, model, X_val: pd.Series, y_val: pd.Series) -> dict:
    start = time.perf_counter()
    preds = model.predict(X_val)
    elapsed_ms = (time.perf_counter() - start) * 1000
    avg_latency_ms = elapsed_ms / max(len(X_val), 1)

    return {
        "model_name": name,
        "accuracy": round(float(accuracy_score(y_val, preds)), 4),
        "precision_macro": round(float(precision_score(y_val, preds, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_val, preds, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_val, preds, average="macro", zero_division=0)), 4),
        "avg_inference_ms": round(float(avg_latency_ms), 4),
    }


def main() -> None:
    os.makedirs("models", exist_ok=True)
    train_df = pd.read_csv("data/processed/train.csv", encoding="utf-8")
    val_df = pd.read_csv("data/processed/val.csv", encoding="utf-8")

    X_train, y_train = train_df["texto"], train_df["categoria"]
    X_val, y_val = val_df["texto"], val_df["categoria"]

    tfidf_params = dict(ngram_range=(1, 2), min_df=1, max_df=0.95, sublinear_tf=True)

    candidates = [
        (
            "Regressão Logística (TF-IDF + Calibração Platt)",
            CalibratedClassifierCV(
                Pipeline([
                    ("tfidf", TfidfVectorizer(**tfidf_params)),
                    ("clf", LogisticRegression(max_iter=1000, C=2.0, random_state=RANDOM_STATE)),
                ]),
                method="sigmoid",
                cv=5,
            ),
        ),
        (
            "SVM Linear Calibrado (TF-IDF + LinearSVC)",
            CalibratedClassifierCV(
                Pipeline([
                    ("tfidf", TfidfVectorizer(**tfidf_params)),
                    ("clf", LinearSVC(C=1.0, random_state=RANDOM_STATE)),
                ]),
                method="sigmoid",
                cv=5,
            ),
        ),
        (
            "Multinomial Naive Bayes (TF-IDF + NB)",
            Pipeline([
                ("tfidf", TfidfVectorizer(**tfidf_params)),
                ("clf", MultinomialNB(alpha=0.5)),
            ]),
        ),
        (
            "Random Forest (TF-IDF + 50 Árvores)",
            Pipeline([
                ("tfidf", TfidfVectorizer(**tfidf_params)),
                ("clf", RandomForestClassifier(n_estimators=80, max_depth=40, random_state=RANDOM_STATE, n_jobs=-1)),
            ]),
        ),
    ]

    results = []
    trained_models = {}

    print("\n=== BENCHMARK COMPARATIVO DE 4 CLASSIFICADORES NA VALIDAÇÃO ===")
    for name, model in candidates:
        model.fit(X_train, y_train)
        metrics = evaluate_model(name, model, X_val, y_val)
        results.append(metrics)
        trained_models[name] = model
        print(
            f"- {metrics['model_name']}:\n"
            f"  Acurácia={metrics['accuracy']:.4f} | Precisão={metrics['precision_macro']:.4f} | "
            f"Recall={metrics['recall_macro']:.4f} | F1-Macro={metrics['f1_macro']:.4f} | "
            f"Latência={metrics['avg_inference_ms']:.4f} ms/msg"
        )

    best_metric = max(results, key=lambda m: (m["f1_macro"], m["accuracy"]))
    winner_name = best_metric["model_name"]
    winner_model = trained_models[winner_name]

    joblib.dump(winner_model, "models/lora_classifier.joblib")
    report = {
        "winner": winner_name,
        "random_state": RANDOM_STATE,
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "results": results,
    }
    with open("models/comparison_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n[VENCEDOR CALIBRADO SALVO] {winner_name} -> models/lora_classifier.joblib")


if __name__ == "__main__":
    main()


