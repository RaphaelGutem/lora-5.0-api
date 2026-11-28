import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score


def main() -> None:
    model = joblib.load("models/lora_classifier.joblib")
    train_df = pd.read_csv("data/processed/train.csv", encoding="utf-8")
    val_df = pd.read_csv("data/processed/val.csv", encoding="utf-8")
    test_df = pd.read_csv("data/processed/test.csv", encoding="utf-8")

    print("=== 1. PARTICIONAMENTO DOS DADOS ===")
    print(f"Treino (Balanceado com Oversampling): {len(train_df)} | Validação: {len(val_df)} | Teste: {len(test_df)}")

    y_test = test_df["categoria"]
    y_pred = model.predict(test_df["texto"])
    labels = sorted(y_test.unique())

    print("\n=== 2. DESEMPENHO NO CONJUNTO DE TESTE ISOLADO ===")
    print(f"F1-Score Macro: {f1_score(y_test, y_pred, average='macro'):.4f}")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("=== 3. MATRIZ DE CONFUSÃO (TESTE) ===")
    cm_df = pd.DataFrame(confusion_matrix(y_test, y_pred, labels=labels), index=labels, columns=labels)
    print(cm_df.to_string())

    # Extrai o pipeline base do primeiro fold calibrado para inspeção dos pesos TF-IDF + Regressão Logística
    base_pipe = model.calibrated_classifiers_[0].estimator
    tfidf = base_pipe.named_steps["tfidf"]
    clf = base_pipe.named_steps["clf"]
    feature_names = np.array(tfidf.get_feature_names_out())

    print("\n=== 4. PALAVRAS-CHAVE MAIS RELEVANTES POR CATEGORIA (PESOS DO MODELO) ===")
    for idx, category in enumerate(clf.classes_):
        top_indices = np.argsort(clf.coef_[idx])[-6:][::-1]
        top_terms = [f"{feature_names[i]} ({clf.coef_[idx][i]:.2f})" for i in top_indices]
        print(f"- {category}: {', '.join(top_terms)}")


if __name__ == "__main__":
    main()
