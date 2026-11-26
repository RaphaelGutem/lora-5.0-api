import joblib
import pandas as pd
from sklearn.metrics import classification_report

pipeline = joblib.load("models/lora_classifier.joblib")
train_df = pd.read_csv("data/processed/train.csv")
val_df = pd.read_csv("data/processed/val.csv")
test_df = pd.read_csv("data/processed/test.csv")

print("=== LORA 5.0 - RELATORIO DE EXPLICABILIDADE E METRICAS ===")
print(f"Dataset: {len(train_df)+len(val_df)+len(test_df)} registros (Treino: {len(train_df)} | Validacao: {len(val_df)} | Teste: {len(test_df)})\n")

vectorizer = pipeline.named_steps.get("tfidf") or pipeline.steps[0][1]
clf = pipeline.named_steps.get("clf") or pipeline.steps[-1][1]
feature_names = vectorizer.get_feature_names_out()

print("--- PARAMETROS EXPLICATIVOS (TOP 6 PESOS POR CLASSE) ---")
for idx, category in enumerate(clf.classes_):
    top_indices = clf.coef_[idx].argsort()[-6:][::-1]
    top_terms = [f"{feature_names[i]} ({clf.coef_[idx][i]:+.2f})" for i in top_indices]
    print(f"* {category}: {', '.join(top_terms)}")

text_col = "text" if "text" in test_df.columns else test_df.columns[0]
label_col = "category" if "category" in test_df.columns else ("label" if "label" in test_df.columns else test_df.columns[1])
y_pred = pipeline.predict(test_df[text_col])

print(f"\n--- METRICAS NO TESTE ISOLADO (n={len(test_df)}) ---")
print(classification_report(test_df[label_col], y_pred, digits=4))
