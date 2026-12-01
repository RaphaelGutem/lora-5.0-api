import json
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

ROBUSTNESS_CASES = [
    ("Tem um buraco fundo no asfalto da rua", "Buracos e danos nas vias"),
    ("A rua ficou um breu total, poste apagado", "Ilumina\u00e7\u00e3o p\u00fablica"),
    ("L\u00e2mpada queimada na esquina deixando tudo escuro", "Ilumina\u00e7\u00e3o p\u00fablica"),
    ("Montanha de lixo e entulho fedendo na cal\u00e7ada", "Coleta de lixo e limpeza urbana"),
    ("Esgoto estourado jorrando \u00e1gua suja na porta de casa", "Saneamento e esgoto"),
    ("Boca de lobo entupida alagando tudo quando chove", "Alagamentos e drenagem"),
    ("Falta rampa para cadeirante e a cal\u00e7ada t\u00e1 toda quebrada", "Cal\u00e7adas e acessibilidade"),
    ("\u00c1rvore gigante tombando em cima dos fios da rua", "\u00c1rvores e \u00e1reas p\u00fablicas"),
    ("Sem\u00e1foro apagado no cruzamento causando risco de batida", "Outros problemas urbanos"),
    ("Cratera no meio da pista furando pneu dos carros", "Buracos e danos nas vias"),
    ("Buraqueira danada na ladeira impedindo o buz\u00e3o de passar", "Buracos e danos nas vias"),
    ("Jogaram um monte de metralha e lixo na esquina", "Coleta de lixo e limpeza urbana"),
    ("Deu uma chuvinha e a rua virou um rio pq o bueiro t\u00e1 entupido", "Alagamentos e drenagem"),
    ("Poste apagado deixou o beco num breu s\u00f3", "Ilumina\u00e7\u00e3o p\u00fablica"),
    ("Esgoto podre estourado correndo na vala da rua", "Saneamento e esgoto"),
    ("Escadaria do morro toda quebrada e sem corrim\u00e3o", "Cal\u00e7adas e acessibilidade"),
    ("Galho de \u00e1rvore enganchado na fia\u00e7\u00e3o da pra\u00e7a", "\u00c1rvores e \u00e1reas p\u00fablicas"),
    ("Sinal de tr\u00e2nsito piscando no amarelo o dia inteiro", "Outros problemas urbanos"),
    ("burako enorme no asfaldo da avenida", "Buracos e danos nas vias"),
    ("lampda do posti keimada na rua", "Ilumina\u00e7\u00e3o p\u00fablica"),
    ("esgotu vasando agua suja na frente de ksa", "Saneamento e esgoto"),
    ("caminhao do licho nao paso essa semana", "Coleta de lixo e limpeza urbana"),
    ("galeria pluvial intupida alagano a rua toda", "Alagamentos e drenagem"),
    ("kalsada toda kebrada sem rampa de cadeirante", "Cal\u00e7adas e acessibilidade"),
    ("av principal cheia de buraco prox a parada", "Buracos e danos nas vias"),
    ("iluminacao publica apagada na travessa desde ontem", "Ilumina\u00e7\u00e3o p\u00fablica"),
    ("ESGOTO ESTOURADO NA PORTA DE CASA SOCORRO", "Saneamento e esgoto"),
    ("LIXO ACUMULADO NA ESQUINA FEDENDO MUITO", "Coleta de lixo e limpeza urbana"),
    ("arvore caiu na pista bloq a passagem dos carros", "\u00c1rvores e \u00e1reas p\u00fablicas"),
    ("barreira com risco de deslizamento no morro", "Outros problemas urbanos"),
]


def multiclass_brier_score(y_true: np.ndarray, proba: np.ndarray, classes: list[str]) -> float:
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_onehot = np.zeros_like(proba)
    for row_idx, label in enumerate(y_true):
        y_onehot[row_idx, class_to_idx[label]] = 1.0
    return float(np.mean(np.sum((proba - y_onehot) ** 2, axis=1)))


def calibrate_thresholds(val_df: pd.DataFrame, model) -> dict:
    proba = model.predict_proba(val_df["texto"].astype(str))
    preds = model.classes_[np.argmax(proba, axis=1)]
    confs = np.max(proba, axis=1)
    y_val = val_df["categoria"].astype(str).values

    best_high = 0.40
    best_prec = 0.0
    for cand in np.arange(0.35, 0.75, 0.05):
        mask = confs >= cand
        if mask.sum() >= max(10, int(0.45 * len(y_val))):
            prec = float(np.mean(preds[mask] == y_val[mask]))
            if prec >= 0.90 and prec >= best_prec:
                best_prec = prec
                best_high = round(float(cand), 2)

    best_inter = round(max(0.20, best_high - 0.15), 2)
    mask_high = confs >= best_high
    mask_inter = (confs >= best_inter) & (confs < best_high)
    mask_low = confs < best_inter

    return {
        "high": best_high,
        "intermediate": best_inter,
        "val_high_precision": round(float(np.mean(preds[mask_high] == y_val[mask_high])) if mask_high.sum() else 0.0, 4),
        "val_high_count": int(mask_high.sum()),
        "val_inter_count": int(mask_inter.sum()),
        "val_low_count": int(mask_low.sum()),
        "val_total": int(len(y_val)),
    }


def main() -> None:
    os.makedirs("models", exist_ok=True)
    model = joblib.load("models/lora_classifier.joblib")
    val_df = pd.read_csv("data/processed/val.csv", encoding="utf-8")
    test_df = pd.read_csv("data/processed/test.csv", encoding="utf-8")

    thresholds = calibrate_thresholds(val_df, model)

    X_test = test_df["texto"].astype(str)
    y_test = test_df["categoria"].astype(str).values
    proba = model.predict_proba(X_test)
    classes = list(model.classes_)
    y_pred = np.array([classes[i] for i in np.argmax(proba, axis=1)])
    confs = np.max(proba, axis=1)

    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    brier = multiclass_brier_score(y_test, proba, classes)

    t_high = thresholds["high"]
    t_inter = thresholds["intermediate"]
    m_high = confs >= t_high
    m_inter = (confs >= t_inter) & (confs < t_high)
    m_low = confs < t_inter

    test_coverage = {
        "high_count": int(m_high.sum()),
        "high_precision": round(float(np.mean(y_pred[m_high] == y_test[m_high])) if m_high.sum() else 0.0, 4),
        "intermediate_count": int(m_inter.sum()),
        "low_count": int(m_low.sum()),
        "total_test_samples": int(len(y_test)),
    }

    print("\n=== AVALIA\u00c7\u00c3O FINAL NO CONJUNTO DE TESTE ISOLADO (SERVI\u00c7OS IN\u00c9DITOS) ===")
    print(f"Amostras de Teste: {len(y_test)}")
    print(f"Acur\u00e1cia: {acc:.4f}")
    print(f"Precis\u00e3o Macro: {prec_macro:.4f}")
    print(f"Recall Macro: {rec_macro:.4f}")
    print(f"F1-Score Macro: {f1_macro:.4f}")
    print(f"Brier Score Multiclasse (Calibra\u00e7\u00e3o): {brier:.4f}")
    print(f"Limiares Calibrados -> Alta >= {t_high:.2f} | Intermedi\u00e1ria >= {t_inter:.2f} | Baixa < {t_inter:.2f}")
    print(f"Cobertura no Teste -> Alta: {test_coverage['high_count']}/{len(y_test)} (Precis\u00e3o={test_coverage['high_precision']*100:.2f}%) | Intermedi\u00e1ria: {test_coverage['intermediate_count']}/{len(y_test)} | Baixa: {test_coverage['low_count']}/{len(y_test)}")

    print("\n=== RELAT\u00d3RIO POR CATEGORIA (TESTE) ===")
    print(classification_report(y_test, y_pred, digits=2, zero_division=0))

    errors = []
    for txt, exp, pred, conf in zip(X_test, y_test, y_pred, confs):
        if exp != pred:
            errors.append({
                "texto": txt,
                "esperado": exp,
                "previsto": pred,
                "confianca": round(float(conf), 4),
            })

    print(f"=== AN\u00c1LISE DE ERROS NO TESTE ({len(errors)} erros em {len(y_test)} amostras) ===")
    for err in errors:
        print(f"- Texto: \"{err['texto']}\"")
        print(f"  Esperado: {err['esperado']} | Previsto: {err['previsto']} (Confian\u00e7a={err['confianca']:.2f})")

    with open("models/error_analysis.json", "w", encoding="utf-8") as f:
        json.dump({"total_test": int(len(y_test)), "total_errors": len(errors), "errors": errors}, f, ensure_ascii=False, indent=2)

    cm = confusion_matrix(y_test, y_pred, labels=classes)
    plt.figure(figsize=(11, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.title(f"Matriz de Confus\u00e3o - Teste Isolado (Acur\u00e1cia={acc:.2%} | F1-Macro={f1_macro:.4f})")
    plt.xlabel("Categoria Prevista")
    plt.ylabel("Categoria Real")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig("models/confusion_matrix.png", dpi=150)
    plt.close()

    print("\n=================================================================")
    print("TESTE DE ROBUSTEZ SEM\u00c2NTICA (30 CASOS: PAR\u00c1FRASES, G\u00cdRIAS, ERROS E ABREVIA\u00c7\u00d5ES)")
    print("=================================================================")
    rob_hits = 0
    for text, expected in ROBUSTNESS_CASES:
        p = model.predict_proba([text])[0]
        pred = classes[int(np.argmax(p))]
        conf = float(np.max(p))
        ok = pred == expected
        if ok:
            rob_hits += 1
        tag = "[OK]" if ok else "[FALHA]"
        print(f"{tag} \"{text}\" -> {pred} (Esperado: {expected} | Conf={conf:.2f})")

    rob_rate = round(rob_hits / len(ROBUSTNESS_CASES), 4)
    print(f"\nTaxa de acerto na su\u00edte de robustez: {rob_hits}/{len(ROBUSTNESS_CASES)} ({rob_rate*100:.2f}%)")

    metadata = {
        "model_type": "LogisticRegression + Platt Calibration (CalibratedClassifierCV)",
        "classes": classes,
        "test_samples": int(len(y_test)),
        "accuracy": round(float(acc), 4),
        "precision_macro": round(float(prec_macro), 4),
        "recall_macro": round(float(rec_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "brier_score_multiclass": round(float(brier), 4),
        "confidence_thresholds": {
            "high": thresholds["high"],
            "intermediate": thresholds["intermediate"],
        },
        "calibration_coverage": {
            "validation": thresholds,
            "test": test_coverage,
        },
        "robustness_test": {
            "hits": rob_hits,
            "total": len(ROBUSTNESS_CASES),
            "accuracy": rob_rate,
        },
    }
    with open("models/model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\n[SUCESSO] Artefatos atualizados em models/ (confusion_matrix.png, model_metadata.json, error_analysis.json)")


if __name__ == "__main__":
    main()
