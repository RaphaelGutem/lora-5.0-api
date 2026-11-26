import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def main() -> None:
    model = joblib.load("models/lora_classifier.joblib")
    val_df = pd.read_csv("data/processed/val.csv", encoding="utf-8")
    test_df = pd.read_csv("data/processed/test.csv", encoding="utf-8")

    # 1. Calibração empírica das faixas de confiança usando o conjunto de VALIDAÇÃO
    val_probs = model.predict_proba(val_df["texto"])
    val_max_probs = np.max(val_probs, axis=1)
    val_preds = model.predict(val_df["texto"])
    val_correct = (val_preds == val_df["categoria"].values)

    # Limiares orientados pela distribuição empírica de acerto na validação
    high_threshold = round(float(np.percentile(val_max_probs[val_correct], 35)), 2)
    low_threshold = round(float(np.percentile(val_max_probs, 15)), 2)
    # Garante separação mínima coerente entre faixas
    high_threshold = max(0.45, min(high_threshold, 0.80))
    low_threshold = max(0.20, min(low_threshold, high_threshold - 0.10))

    # 2. Avaliação final no conjunto de TESTE isolado
    X_test, y_test = test_df["texto"], test_df["categoria"]
    y_pred = model.predict(X_test)
    labels = sorted(y_test.unique())

    test_metrics = {
        "test_samples": len(test_df),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "confidence_thresholds": {
            "high": high_threshold,
            "intermediate": low_threshold,
        },
    }

    print("\n=== AVALIAÇÃO FINAL NO CONJUNTO DE TESTE ISOLADO ===")
    print(f"Amostras de Teste: {test_metrics['test_samples']}")
    print(f"Acurácia: {test_metrics['accuracy']:.4f}")
    print(f"Precisão Macro: {test_metrics['precision_macro']:.4f}")
    print(f"Recall Macro: {test_metrics['recall_macro']:.4f}")
    print(f"F1-Score Macro: {test_metrics['f1_macro']:.4f}")
    print(
        f"Limiares Calibrados -> Alta >= {high_threshold:.2f} | "
        f"Intermediária >= {low_threshold:.2f} | Baixa < {low_threshold:.2f}"
    )
    print("\n=== RELATÓRIO POR CATEGORIA (TESTE) ===")
    print(classification_report(y_test, y_pred, zero_division=0))

    # 3. Matriz de Confusão 8x8
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plt.figure(figsize=(11, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title("Matriz de Confusão - Classificador Lora 5.0 (Conjunto de Teste)")
    plt.xlabel("Categoria Predita")
    plt.ylabel("Categoria Real")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig("models/confusion_matrix.png", dpi=150)
    plt.close()

    with open("models/model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2, ensure_ascii=False)

    print("[SUCESSO] Matriz de confusão salva em models/confusion_matrix.png")
    print("[SUCESSO] Metadados e limiares salvos em models/model_metadata.json")


if __name__ == "__main__":
    main()
