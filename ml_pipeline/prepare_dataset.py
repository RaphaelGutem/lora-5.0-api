import os
import re
import unicodedata
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils import resample

RANDOM_STATE = 42

SERVICE_KEYWORDS = [
    ("Saneamento e esgoto", ["esgoto", "saneamento", "sanear", "fossa", "dejeto", "rede coletora"]),
    ("Alagamentos e drenagem", ["drenagem", "alagamento", "galeria", "canaleta", "canal", "boca de lobo", "bueiro", "desobstrucao", "riacho", "enchente"]),
    ("Buracos e danos nas vias", ["tapa-buraco", "tapa buraco", "buraco", "recapeamento", "pavimentacao", "pavimento", "asfalto", "asfaltico", "terraplanagem", "via", "lombada", "paralelepipedo"]),
    ("Cal\u00e7adas e acessibilidade", ["calcada", "acessibilidade", "rampa", "passeio", "escadaria", "corrimao", "pedestre"]),
    ("Ilumina\u00e7\u00e3o p\u00fablica", ["iluminacao", "luminaria", "poste", "lampada", "luz", "circuito", "refletor"]),
    ("Coleta de lixo e limpeza urbana", ["lixo", "coleta", "limpeza urbana", "varricao", "capinacao", "entulho", "descarte", "residuo", "metralha"]),
    ("\u00c1rvores e \u00e1reas p\u00fablicas", ["arvore", "poda", "praca", "parque", "jardim", "jardinagem", "area verde", "vegetacao", "erradicacao"]),
    ("Outros problemas urbanos", ["semaforo", "transito", "sinalizacao", "barreira", "arrimo", "lona", "defesa civil", "cttu", "fiscalizacao", "poluicao", "obra", "abandonado"]),
]


def normalize_text(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(text).lower().strip())
    clean = "".join(c for c in nfkd if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", clean)


def extract_service_group(text: str, origem: str) -> str:
    norm = normalize_text(text)
    if origem == "dados_recife_156":
        prefix = re.split(r"\bno bairro\b", norm)[0].strip()
        return f"156::{prefix}"
    if origem == "ouvidoria_recife_2024_2025":
        prefix = norm.split("-")[0].strip()
        return f"ouv::{prefix}"
    return f"nat::{hash(norm)}"


def map_to_official_category(raw_label: str) -> str | None:
    norm = normalize_text(raw_label)
    for official_cat, keywords in SERVICE_KEYWORDS:
        if any(kw in norm for kw in keywords):
            return official_cat
    return None


def sample_per_category(df: pd.DataFrame, max_per_cat: int) -> pd.DataFrame:
    if df.empty or "categoria" not in df.columns:
        return pd.DataFrame(columns=["texto", "categoria", "origem"])
    parts = []
    for _, grp in df.groupby("categoria"):
        parts.append(grp.sample(n=min(len(grp), max_per_cat), random_state=RANDOM_STATE))
    return pd.concat(parts, ignore_index=True) if parts else df


def load_recife_156(path: str, max_per_category: int = 80) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=["texto", "categoria", "origem"])
    df = pd.read_csv(path, sep=";", header=None, encoding="utf-8", on_bad_lines="skip")

    records = []
    for _, row in df.iterrows():
        if len(row) < 7:
            continue
        grupo = str(row.iloc[1]).strip()
        service = str(row.iloc[3]).strip()
        bairro = str(row.iloc[6]).strip().title()
        if not service or service.lower() in ("nan", "servico_descricao", "servico"):
            continue
        cat = map_to_official_category(f"{grupo} {service}")
        if not cat:
            continue
        text = f"Solicita\u00e7\u00e3o de {service.lower()}" + (f" no bairro {bairro}" if bairro and bairro.lower() not in ("nan", "bairro") else "")
        records.append({"texto": text, "categoria": cat, "origem": "dados_recife_156"})

    if not records:
        return pd.DataFrame(columns=["texto", "categoria", "origem"])

    res = pd.DataFrame(records).drop_duplicates(subset=["texto"])
    res = sample_per_category(res, max_per_category)
    print(f"[INFO] Registros extra\u00eddos da Central 156 Recife: {len(res)}")
    return res


def load_ouvidoria_recife(paths: list[str], max_per_category: int = 35) -> pd.DataFrame:
    records = []
    for path in paths:
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, sep=";", encoding="utf-8", on_bad_lines="skip")
        assunto_col = next((c for c in df.columns if "assunto" in normalize_text(c)), None)
        detalhe_col = next((c for c in df.columns if "detalhe" in normalize_text(c) or "especificacao" in normalize_text(c)), None)
        if not assunto_col:
            continue

        for _, row in df.iterrows():
            assunto = str(row.get(assunto_col, "")).strip()
            detalhe = str(row.get(detalhe_col, "")).strip() if detalhe_col else ""
            if not assunto or assunto.lower() == "nan":
                continue
            combined = f"{assunto} - {detalhe}" if detalhe and detalhe.lower() != "nan" else assunto
            cat = map_to_official_category(combined)
            if not cat:
                continue
            records.append({"texto": combined, "categoria": cat, "origem": "ouvidoria_recife_2024_2025"})

    if not records:
        return pd.DataFrame(columns=["texto", "categoria", "origem"])

    df_all = pd.DataFrame(records).drop_duplicates(subset=["texto"])
    sampled = sample_per_category(df_all, max_per_category)
    print(f"[INFO] Registros reais extra\u00eddos da Ouvidoria Recife (2024-2025): {len(sampled)}")
    return sampled


def oversample_training_set(train_df: pd.DataFrame) -> pd.DataFrame:
    max_count = train_df["categoria"].value_counts().max()
    balanced_parts = []
    for _, group in train_df.groupby("categoria"):
        if len(group) < max_count:
            upsampled = resample(group, replace=True, n_samples=max_count, random_state=RANDOM_STATE)
            balanced_parts.append(upsampled)
        else:
            balanced_parts.append(group)
    return pd.concat(balanced_parts, ignore_index=True).sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)


def main() -> None:
    os.makedirs("data/processed", exist_ok=True)

    df_156 = load_recife_156("data/raw/recife_156_2026.csv", max_per_category=80)
    df_ouv = load_ouvidoria_recife([
        "data/raw/ouvidoria_recife_2024.csv",
        "data/raw/ouvidoria_recife_2025.csv",
    ], max_per_category=35)
    df_nat = pd.read_csv("data/raw/relatos_cidadao.csv", encoding="utf-8")
    df_nat["origem"] = "relatos_naturais_curados"
    print(f"[INFO] Registros carregados de relatos_cidadao.csv: {len(df_nat)}")

    df = pd.concat([df_156, df_ouv, df_nat], ignore_index=True)
    df = df.dropna(subset=["texto", "categoria"]).copy()
    df["texto"] = df["texto"].astype(str).str.strip()
    df["categoria"] = df["categoria"].astype(str).str.strip()
    df = df[df["texto"].str.len() >= 10].copy()

    before_dedup = len(df)
    df["_norm"] = df["texto"].apply(normalize_text)
    df = df.drop_duplicates(subset=["_norm"]).drop(columns=["_norm"]).reset_index(drop=True)
    print(f"[INFO] Deduplica\u00e7\u00e3o normalizada: {before_dedup} -> {len(df)} registros \u00fanicos")

    df["service_group"] = [extract_service_group(t, o) for t, o in zip(df["texto"], df["origem"])]

    print("\n=== DISTRIBUI\u00c7\u00c3O \u00daNICA POR CATEGORIA (ANTES DO OVERSAMPLING) ===")
    print(df["categoria"].value_counts())

    print("\n=== DISTRIBUI\u00c7\u00c3O POR ORIGEM ===")
    print(df["origem"].value_counts())
    print(f"\nTotal \u00fanico consolidado: {len(df)} registros | Grupos estruturais \u00fanicos: {df['service_group'].nunique()}")

    n_classes = df["categoria"].nunique()
    sgkf_outer = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    for t_idx, h_idx in sgkf_outer.split(df, df["categoria"], groups=df["service_group"]):
        tr_cand = df.iloc[t_idx].reset_index(drop=True)
        tmp_cand = df.iloc[h_idx].reset_index(drop=True)
        if tr_cand["categoria"].nunique() == n_classes and tmp_cand["categoria"].nunique() == n_classes:
            sgkf_inner = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=RANDOM_STATE)
            v_idx, te_idx = next(sgkf_inner.split(tmp_cand, tmp_cand["categoria"], groups=tmp_cand["service_group"]))
            v_cand = tmp_cand.iloc[v_idx].reset_index(drop=True)
            te_cand = tmp_cand.iloc[te_idx].reset_index(drop=True)
            if v_cand["categoria"].nunique() == n_classes and te_cand["categoria"].nunique() == n_classes:
                train_raw, val_df, test_df = tr_cand, v_cand, te_cand
                break
    else:
        train_raw, val_df, test_df = tr_cand, v_cand, te_cand

    train_balanced = oversample_training_set(train_raw)

    train_balanced.to_csv("data/processed/train.csv", index=False, encoding="utf-8")
    val_df.to_csv("data/processed/val.csv", index=False, encoding="utf-8")
    test_df.to_csv("data/processed/test.csv", index=False, encoding="utf-8")

    print("\n[SUCESSO] Parti\u00e7\u00f5es agrupadas por servi\u00e7o (Zero vazamento de template):")
    print(f"- Treino bruto: {len(train_raw)} -> Ap\u00f3s Oversampling com reposi\u00e7\u00e3o: {len(train_balanced)} ({train_balanced['categoria'].value_counts().iloc[0]} por classe)")
    print(f"- Valida\u00e7\u00e3o in\u00e9dita (servi\u00e7os in\u00e9ditos): {len(val_df)}")
    print(f"- Teste isolado in\u00e9dito (servi\u00e7os in\u00e9ditos): {len(test_df)}")


if __name__ == "__main__":
    main()
