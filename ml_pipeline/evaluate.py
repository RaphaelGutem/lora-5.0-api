import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def find_calibrated_thresholds(val_probs: np.ndarray, val_preds: np.ndarray, y_val: np.ndarray) -> tuple[float, float, dict]:
    """Busca limiares estatísticos na validação garantindo precisão mínima por faixa de operação."""
    max_probs = np.max(val_probs, axis=1)
    correct = (val_preds == y_val)

    # Busca limiar alto onde precisão >= 0.95 (com pelo menos 50% de cobertura)
    high_thr = 0.65
    high_prec = 0.0
    high_cov = 0.0
    for thr in np.arange(0.40, 0.96, 0.01):
        mask = max_probs >= thr
        if mask.sum() >= max(5, int(0.45 * len(y_val))):
            prec = float(correct[mask].mean())
            if prec >= 0.95:
                high_thr = round(float(thr), 2)
                high_prec = round(prec, 4)
                high_cov = round(float(mask.mean()), 4)
                break

    if high_prec == 0.0:
        mask = max_probs >= high_thr
        high_prec = round(float(correct[mask].mean()), 4) if mask.any() else 0.0
        high_cov = round(float(mask.mean()), 4)

    # Busca limiar intermediário onde precisão >= 0.85
    low_thr = max(0.25, round(high_thr - 0.18, 2))
    for thr in np.arange(0.20, high_thr, 0.01):
        mask = max_probs >= thr
        if mask.sum() >= max(8, int(0.75 * len(y_val))):
            prec = float(correct[mask].mean())
            if prec >= 0.85:
                low_thr = round(float(thr), 2)
                break

    low_thr = min(low_thr, round(high_thr - 0.05, 2))
    inter_mask = (max_probs >= low_thr) & (max_probs < high_thr)
    inter_prec = round(float(correct[inter_mask].mean()), 4) if inter_mask.any() else 0.0

    stats = {
        "high_band_precision_val": high_prec,
        "high_band_coverage_val": high_cov,
        "intermediate_band_precision_val": inter_prec,
    }
    return high_thr, low_thr, stats


def main() -> None:
    model = joblib.load("models/lora_classifier.joblib")
    val_df = pd.read_csv("data/processed/val.csv", encoding="utf-8")
    test_df = pd.read_csv("data/processed/test.csv", encoding="utf-8")

    # 1. Calibração estatística das faixas de confiança usando o conjunto de VALIDAÇÃO
    val_probs = model.predict_proba(val_df["texto"])
    val_preds = model.predict(val_df["texto"])
    y_val = val_df["categoria"].values

    high_threshold, low_threshold, val_band_stats = find_calibrated_thresholds(val_probs, val_preds, y_val)

    # 2. Avaliação final no conjunto de TESTE isolado
    X_test, y_test = test_df["texto"], test_df["categoria"]
    test_probs = model.predict_proba(X_test)
    test_max_probs = np.max(test_probs, axis=1)
    y_pred = model.predict(X_test)
    labels = sorted(y_test.unique())

    # Brier Score multiclasse (mede a qualidade da calibração probabilística: quanto menor, melhor)
    y_test_bin = pd.get_dummies(y_test).reindex(columns=model.classes_, fill_value=0).values
    brier_multiclass = round(float(np.mean(np.sum((test_probs - y_test_bin) ** 2, axis=1))), 4)

    test_metrics = {
        "test_samples": len(test_df),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "brier_score_multiclass": brier_multiclass,
        "confidence_thresholds": {
            "high": high_threshold,
            "intermediate": low_threshold,
        },
        "validation_calibration_stats": val_band_stats,
    }

    print("\n=== AVALIAÇÃO FINAL NO CONJUNTO DE TESTE ISOLADO ===")
    print(f"Amostras de Teste: {test_metrics['test_samples']}")
    print(f"Acurácia: {test_metrics['accuracy']:.4f}")
    print(f"Precisão Macro: {test_metrics['precision_macro']:.4f}")
    print(f"Recall Macro: {test_metrics['recall_macro']:.4f}")
    print(f"F1-Score Macro: {test_metrics['f1_macro']:.4f}")
    print(f"Brier Score Multiclasse (Calibração): {brier_multiclass:.4f}")
    print(
        f"Limiares Calibrados -> Alta >= {high_threshold:.2f} (Precisão Val={val_band_stats['high_band_precision_val']:.2%}) | "
        f"Intermediária >= {low_threshold:.2f} | Baixa < {low_threshold:.2f}"
    )
    print("\n=== RELATÓRIO POR CATEGORIA (TESTE) ===")
    print(classification_report(y_test, y_pred, zero_division=0))

    # 3. Relatório automático de erros no conjunto de teste
    errors = []
    for idx in range(len(test_df)):
        if y_pred[idx] != y_test.iloc[idx]:
            errors.append({
                "texto": test_df["texto"].iloc[idx],
                "origem": test_df["origem"].iloc[idx] if "origem" in test_df.columns else "desconhecida",
                "categoria_esperada": y_test.iloc[idx],
                "categoria_prevista": y_pred[idx],
                "confianca": round(float(test_max_probs[idx]), 4),
            })

    print(f"=== ANÁLISE DE ERROS NO TESTE ({len(errors)} erros em {len(test_df)} amostras) ===")
    for err in errors:
        print(
            f"- Texto: \"{err['texto']}\"\n"
            f"  Esperado: {err['categoria_esperada']} | Previsto: {err['categoria_prevista']} "
            f"(Confiança={err['confianca']:.2f})"
        )

    with open("models/error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(errors, f, indent=2, ensure_ascii=False)

    # 4. Matriz de Confusão 8x8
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

    print("\n[SUCESSO] Matriz de confusão salva em models/confusion_matrix.png")
    print("[SUCESSO] Metadados e limiares salvos em models/model_metadata.json")
    print("[SUCESSO] Relatório de erros salvo em models/error_analysis.json")


if __name__ == "__main__":
    main()
