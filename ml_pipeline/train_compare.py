import json
import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

RANDOM_STATE = 42


def evaluate_model(name: str, model: Pipeline, X_val: pd.Series, y_val: pd.Series) -> dict:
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

    # Abordagem A: TF-IDF (1,2)-gramas + Regressão Logística
    pipeline_a = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.95, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=2.0, random_state=RANDOM_STATE)),
    ])
    pipeline_a.fit(X_train, y_train)
    metrics_a = evaluate_model("Abordagem A (TF-IDF + Regressão Logística)", pipeline_a, X_val, y_val)

    # Abordagem B: Embeddings Semânticos Latentes (TF-IDF + SVD + Normalizer) + Regressão Logística
    n_components = min(100, len(X_train) - 1)
    pipeline_b = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.95, sublinear_tf=True)),
        ("svd", TruncatedSVD(n_components=n_components, random_state=RANDOM_STATE)),
        ("norm", Normalizer(copy=False)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=2.0, random_state=RANDOM_STATE)),
    ])
    pipeline_b.fit(X_train, y_train)
    metrics_b = evaluate_model("Abordagem B (Embeddings LSA + Regressão Logística)", pipeline_b, X_val, y_val)

    print("\n=== RESULTADOS EXPERIMENTAIS NA VALIDAÇÃO ===")
    for m in (metrics_a, metrics_b):
        print(
            f"- {m['model_name']}:\n"
            f"  Acurácia={m['accuracy']:.4f} | Precisão={m['precision_macro']:.4f} | "
            f"Recall={m['recall_macro']:.4f} | F1-Macro={m['f1_macro']:.4f} | "
            f"Latência={m['avg_inference_ms']:.4f} ms/msg"
        )

    if metrics_a["f1_macro"] >= metrics_b["f1_macro"]:
        winner_name = metrics_a["model_name"]
        winner_model = pipeline_a
    else:
        winner_name = metrics_b["model_name"]
        winner_model = pipeline_b

    joblib.dump(winner_model, "models/lora_classifier.joblib")
    report = {
        "winner": winner_name,
        "random_state": RANDOM_STATE,
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "results": [metrics_a, metrics_b],
    }
    with open("models/comparison_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n[VENCEDOR SALVO] {winner_name} -> models/lora_classifier.joblib")


if __name__ == "__main__":
    main()
