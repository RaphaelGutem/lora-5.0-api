import os
import re
import unicodedata
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

RANDOM_STATE = 42

# 1. Mapeamento completo dos serviços oficiais da Emlurb / Central 156 (Dados Abertos Recife 2026)
SERVICE_TO_CATEGORY = {
    # 1. Buracos e danos nas vias
    "OPERACAO TAPA-BURACO": "Buracos e danos nas vias",
    "OPERACAO TAPA  BURACO VIA SECU": "Buracos e danos nas vias",
    "RECAPEAMENTO ASFALTICO": "Buracos e danos nas vias",
    "RECUPERACAO DE PAVIMENTO PARALELEPIPEDO": "Buracos e danos nas vias",
    "TERRAPLANAGEM DE RUAS": "Buracos e danos nas vias",
    "RECUPERACAO DE PAVIMENTO EM CONCRETO": "Buracos e danos nas vias",
    "RECUP. EM PAV DE CONCRETO": "Buracos e danos nas vias",
    # 2. Iluminação pública
    "MANUTENCAO EM LAMPADA APAGADA": "Iluminação pública",
    "ACENDER CIRCUITO": "Iluminação pública",
    "LUMINARIAS": "Iluminação pública",
    "REPOSICAO DE LUMINARIA": "Iluminação pública",
    "IMPLANTACAO DE POSTE": "Iluminação pública",
    "MANUTENCAO DE POSTE": "Iluminação pública",
    "APAGAR LAMPADA": "Iluminação pública",
    "REPOSICAO DESL. E RET. DE POSTE": "Iluminação pública",
    "REPOSICAO VAO DE REDE": "Iluminação pública",
    "POSICIONAR LUMINARIA": "Iluminação pública",
    "APAGAR CIRCUITO": "Iluminação pública",
    "IMPLANTACAO DE VAO DE REDE": "Iluminação pública",
    "IMPLANTAR LUMINARIA LED": "Iluminação pública",
    # 3. Coleta de lixo e limpeza urbana
    "REMOCAO DE ENTULHOS": "Coleta de lixo e limpeza urbana",
    "CAPINACAO EM VIA PAVIMENTADA": "Coleta de lixo e limpeza urbana",
    "CAPINACAO EM VIA NAO PAVIMENTADA": "Coleta de lixo e limpeza urbana",
    "REGULARIZAR COLETA DOMICILIAR": "Coleta de lixo e limpeza urbana",
    "ERRADICACAO PONTO CRITICO LIXO - ACAO SOCIOAMBIENTAL": "Coleta de lixo e limpeza urbana",
    "LIMPEZA DE ESCADARIAS": "Coleta de lixo e limpeza urbana",
    "RECLAMACAO LIMPEZA URBANA": "Coleta de lixo e limpeza urbana",
    "FISCALIZACAO DE DESCARTE IRREGULAR DE PODA": "Coleta de lixo e limpeza urbana",
    "REGULARIZACAO DE VARRICAO DE VIA OU ESVAZIAR PAPELEIRA": "Coleta de lixo e limpeza urbana",
    "REMOCAO DE ANIMAIS MORTOS PEQUENOS": "Coleta de lixo e limpeza urbana",
    "REMOCAO DE ANIMAIS MORTOS DE GRANDE PORTE": "Coleta de lixo e limpeza urbana",
    "INSTALACAO DE PAPELEIRAS": "Coleta de lixo e limpeza urbana",
    "LIMPEZA DE PRACAS": "Coleta de lixo e limpeza urbana",
    "MUDANCA DE PONTO DE CONFINAMENTO DE LIXO": "Coleta de lixo e limpeza urbana",
    "LIMPEZA DE RUAS - EVENTOS": "Coleta de lixo e limpeza urbana",
    "IMPLANTACAO DE VARRICAO DE VIAS PAVIMENTADA": "Coleta de lixo e limpeza urbana",
    "IMP. COLETA SELETIVA": "Coleta de lixo e limpeza urbana",
    "REG. COLETA SELETIVA": "Coleta de lixo e limpeza urbana",
    "AVAL. INST. DE CESTAS DE LIXO": "Coleta de lixo e limpeza urbana",
    "REMOCAO DE PODA DO CIDADAO": "Coleta de lixo e limpeza urbana",
    "INSTALACAO DE CONTENEDORES DE LIXO": "Coleta de lixo e limpeza urbana",
    "DANO CAUSADO LIMPEZA URBANA": "Coleta de lixo e limpeza urbana",
    "DOACAO DE COLETA SELETIVA": "Coleta de lixo e limpeza urbana",
    # 5. Alagamentos e drenagem
    "LIMPEZA DE GALERIAS E VALETAS": "Alagamentos e drenagem",
    "REPOSICAO TAMPA DE POCO, GALERIAS,MEIO FIO E PRE-MOLDADOS": "Alagamentos e drenagem",
    "RECUP. DE ABATIMENTO GALERIA": "Alagamentos e drenagem",
    "RECUP.DE CANALETAS DE DRENAGEM": "Alagamentos e drenagem",
    "LIMPEZA DE CANALETA": "Alagamentos e drenagem",
    "LIMPEZA DE CANAL": "Alagamentos e drenagem",
    "DESOBSTRUCAO DE BOCA DE LOBO": "Alagamentos e drenagem",
    "REMOCAO DE AREIA OU BARRO DE ENXURRADA": "Alagamentos e drenagem",
    "MANUTENCAO RECUPERACAO DE PAREDE DE CANAIS": "Alagamentos e drenagem",
    "OBRAS DE REQUALIFICACAO DA DRENAGEM URBANA": "Alagamentos e drenagem",
    # 6. Calçadas e acessibilidade
    "RECUPERACAO E MANUTENCAO DAS CALCADAS PUBLICAS DO RECIFE": "Calçadas e acessibilidade",
    "MANUTENCAO RECUPERACAO DE ESCADARIA, CANALETA E CORRIMAO": "Calçadas e acessibilidade",
    "CONSTRUCAO DE RAMPA DE ACESSIBILIDADE": "Calçadas e acessibilidade",
    "RECUP. DE CANALETA DE ESCADARIA": "Calçadas e acessibilidade",
    "MANUTENCAO RECUPERACAO DE PASSARELAS DE PEDESTRES": "Calçadas e acessibilidade",
    # 7. Árvores e áreas públicas
    "VISTORIA DE ARVORES": "Árvores e áreas públicas",
    "PODA DE ARVORES": "Árvores e áreas públicas",
    "RECUP.E MANUT. DE PRACA": "Árvores e áreas públicas",
    "QUEDA DE ARVORE": "Árvores e áreas públicas",
    "QUEDA PARCIAL ARVORE": "Árvores e áreas públicas",
    "ERRADICACAO DE ARVORES": "Árvores e áreas públicas",
    "PLANTIO DE ARVORES": "Árvores e áreas públicas",
    "PLANTIO DE ARVORES OU ARBUSTO": "Árvores e áreas públicas",
    "CAPINACAO DE PRACAS AREAS VERD": "Árvores e áreas públicas",
    "RECUP. DE BRINQUEDOS EM PRACAS": "Árvores e áreas públicas",
    "LIMPEZA DE COQUEIROS PALMEIRAS": "Árvores e áreas públicas",
    "MANUT. EM CAMPOS QUADRAS POLIESPORTIVAS": "Árvores e áreas públicas",
    "RECLAMACOES DE PRACAS E PARQUES": "Árvores e áreas públicas",
    "DESTOCA DE ARVORE": "Árvores e áreas públicas",
    "REQUALIFICACAO DE PRACA": "Árvores e áreas públicas",
    "RECUP.DA VEGETACAO DE PRACAS": "Árvores e áreas públicas",
    # 8. Outros problemas urbanos
    "MANUTENCAO RECUPERACAO EM MUROS DE ARRIMO": "Outros problemas urbanos",
    "REPOSICAO DE PLACAS": "Outros problemas urbanos",
    "REPOSICAO OU RECUPERACAO DE PLACAS DE SINALIZACAO DE TRANSITO": "Outros problemas urbanos",
    "MANUTENCAO DE SEMAFOROS": "Outros problemas urbanos",
    "DENUNCIA DE ARBOVIROSES (DENGUE, CHIKUNGUNYA, ZIKA VIRUS)": "Outros problemas urbanos",
    "DENUNCIA PARA REMOCAO DE VEICULO ABANDONADO": "Outros problemas urbanos",
    "FISCALIZACAO EM TERRENO IRREGULAR": "Outros problemas urbanos",
    "MANUTENCAO RECUPERACAO DE PONTILHOES E GUARDA-CORPO": "Outros problemas urbanos",
    "PINTURA DE MEIO FIO": "Outros problemas urbanos",
    "MANUT. E RECUP. DE BANHEIROS PUBLICOS": "Outros problemas urbanos",
    "MANUT. RECUP. EM MONUMENTOS": "Outros problemas urbanos",
    "MANUTENCAO RECUPERACAO DE EQUIPAMENTOS E PROPRIOS MUNICIPAIS": "Outros problemas urbanos",
    "MANUTENCAO RECUPERACAO DE PONTES E VIADUTOS DA CIDADE DO RECIFE": "Outros problemas urbanos",
    "RECLAMACAO CONTENEDOR-CACAMBA ESTACIONARIA": "Outros problemas urbanos",
}

# 2. Mapeamento oficial dos Assuntos da Ouvidoria Geral do Recife (2024-2025)
OUVIDORIA_ASSUNTO_TO_CATEGORY = {
    "PAVIMENTACAO": "Buracos e danos nas vias",
    "RECAPEAMENTO": "Buracos e danos nas vias",
    "ILUMINACAO PUBLICA": "Iluminação pública",
    "COLETA DE LIXO": "Coleta de lixo e limpeza urbana",
    "DESCARTE IRREGULAR DE LIXO": "Coleta de lixo e limpeza urbana",
    "CAPINACAO": "Coleta de lixo e limpeza urbana",
    "MANUTENCAO E LIMPEZA URBANA": "Coleta de lixo e limpeza urbana",
    "SANEAR": "Saneamento e esgoto",
    "ESGOTO": "Saneamento e esgoto",
    "SANEAMENTO": "Saneamento e esgoto",
    "DRENAGEM": "Alagamentos e drenagem",
    "ALAGAMENTO": "Alagamentos e drenagem",
    "DESOBSTRUCAO": "Alagamentos e drenagem",
    "ACESSIBILIDADE": "Calçadas e acessibilidade",
    "CALCADA": "Calçadas e acessibilidade",
    "PODA": "Árvores e áreas públicas",
    "PRACA": "Árvores e áreas públicas",
    "PARQUES": "Árvores e áreas públicas",
    "SEMAFORO": "Outros problemas urbanos",
    "SINALIZACAO": "Outros problemas urbanos",
    "CARRO ABANDONADO": "Outros problemas urbanos",
    "IMOVEL ABANDONADO": "Outros problemas urbanos",
    "CONSTRUCAO IRREGULAR": "Outros problemas urbanos",
    "POLUICAO SONORA": "Outros problemas urbanos",
    "PERTUBACAO DO SOSSEGO": "Outros problemas urbanos",
    "LOMBADA": "Outros problemas urbanos",
    "FAIXA DE PEDESTRE": "Outros problemas urbanos",
    "CICLOFAIXA": "Outros problemas urbanos",
    "CRIME AMBIENTAL": "Outros problemas urbanos",
}


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b", "[CPF]", text)
    text = re.sub(r"\b\(?\d{2}\)?\s?9?\d{4}-?\d{4}\b", "[TELEFONE]", text)
    return text


def normalize_key(value: str) -> str:
    if not isinstance(value, str):
        return ""
    nfkd = unicodedata.normalize("NFKD", value.lower().strip())
    no_accents = "".join(c for c in nfkd if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9\s]", "", no_accents).strip()


def normalize_upper(value: str) -> str:
    if not isinstance(value, str):
        return ""
    nfkd = unicodedata.normalize("NFKD", value.upper().strip())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def load_public_recife_156(filepath: str) -> pd.DataFrame:
    if not os.path.exists(filepath):
        print(f"[AVISO] Arquivo 156 não encontrado em: {filepath}")
        return pd.DataFrame(columns=["texto", "categoria", "origem"])

    df = pd.read_csv(filepath, encoding="utf-8", sep=";", low_memory=False)
    df["service_norm"] = df["SERVICO_DESCRICAO"].apply(normalize_upper)
    df["categoria"] = df["service_norm"].map(SERVICE_TO_CATEGORY)
    df = df.dropna(subset=["categoria"]).copy()

    records = []
    for (srv, grp), group_df in df.groupby(["SERVICO_DESCRICAO", "GRUPOSERVICO_DESCRICAO"]):
        cat = group_df["categoria"].iloc[0]
        srv_clean = srv.strip().capitalize()
        grp_clean = grp.strip().capitalize()
        records.append({"texto": srv_clean, "categoria": cat, "origem": "dados_recife_156"})
        records.append({"texto": f"{grp_clean}: {srv_clean}", "categoria": cat, "origem": "dados_recife_156"})

        bairros = group_df["BAIRRO"].dropna().unique()[:4]
        for bairro in bairros:
            b_clean = str(bairro).strip().title()
            records.append({
                "texto": f"Solicitação de {srv_clean.lower()} no bairro {b_clean}",
                "categoria": cat,
                "origem": "dados_recife_156",
            })

    result = pd.DataFrame(records).drop_duplicates(subset=["texto"])
    print(f"[INFO] Registros extraídos da Central 156 Recife: {len(result)}")
    return result


def load_ouvidoria_recife(filepaths: list[str]) -> pd.DataFrame:
    frames = []
    for fp in filepaths:
        if not os.path.exists(fp):
            continue
        with open(fp, "r", encoding="utf-8-sig", errors="ignore") as f:
            first_line = f.readline()
        skip = 1 if first_line.strip().startswith(";") or "Ano" not in first_line else 0
        df = pd.read_csv(fp, sep=";", skiprows=skip, encoding="utf-8-sig", on_bad_lines="skip")
        df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
        frames.append(df)

    if not frames:
        print("[AVISO] Nenhum CSV da Ouvidoria encontrado em data/raw/.")
        return pd.DataFrame(columns=["texto", "categoria", "origem"])

    full_ouv = pd.concat(frames, ignore_index=True)
    full_ouv["assunto_norm"] = full_ouv["Assunto"].apply(normalize_upper)
    full_ouv["categoria"] = full_ouv["assunto_norm"].map(OUVIDORIA_ASSUNTO_TO_CATEGORY)
    full_ouv = full_ouv.dropna(subset=["categoria"]).copy()

    records = []
    for (orgao, natureza, assunto), grp in full_ouv.groupby(["Órgão/Entidade", "Natureza da Manifestação", "Assunto"]):
        cat = grp["categoria"].iloc[0]
        org_clean = str(orgao).strip()
        nat_clean = str(natureza).strip().lower()
        ass_clean = str(assunto).strip()
        records.append({
            "texto": f"{nat_clean.capitalize()} na ouvidoria ({org_clean}) sobre {ass_clean.lower()}",
            "categoria": cat,
            "origem": "ouvidoria_recife_2024_2025",
        })
        records.append({
            "texto": f"{ass_clean} - {org_clean}",
            "categoria": cat,
            "origem": "ouvidoria_recife_2024_2025",
        })

    result = pd.DataFrame(records).drop_duplicates(subset=["texto"])
    print(f"[INFO] Registros reais extraídos da Ouvidoria Recife (2024-2025): {len(result)}")
    return result


def oversample_training_set(train_df: pd.DataFrame) -> pd.DataFrame:
    """Aplica Oversampling estratificado exclusivamente no treino para equilibrar classes minoritárias."""
    max_count = train_df["categoria"].value_counts().max()
    balanced_parts = []
    for _, group in train_df.groupby("categoria"):
        if len(group) < max_count:
            upsampled = resample(
                group,
                replace=True,
                n_samples=max_count,
                random_state=RANDOM_STATE,
            )
            balanced_parts.append(upsampled)
        else:
            balanced_parts.append(group)
    balanced_df = pd.concat(balanced_parts, ignore_index=True)
    return balanced_df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)


def main() -> None:
    os.makedirs("data/processed", exist_ok=True)
    recife_156_df = load_public_recife_156("data/raw/recife_156_2026.csv")
    ouvidoria_df = load_ouvidoria_recife([
        "data/raw/ouvidoria_recife_2024.csv",
        "data/raw/ouvidoria_recife_2025.csv",
    ])

    citizen_path = "data/raw/relatos_cidadao.csv"
    if os.path.exists(citizen_path):
        citizen_df = pd.read_csv(citizen_path, encoding="utf-8")
        print(f"[INFO] Registros carregados de relatos_cidadao.csv: {len(citizen_df)}")
        full_df = pd.concat([recife_156_df, ouvidoria_df, citizen_df], ignore_index=True)
    else:
        full_df = pd.concat([recife_156_df, ouvidoria_df], ignore_index=True)

    full_df["texto"] = full_df["texto"].apply(clean_text)
    full_df = full_df[full_df["texto"].str.len() >= 5].copy()

    # Deduplicação estrita por chave normalizada
    full_df["dedup_key"] = full_df["texto"].apply(normalize_key)
    before_dedup = len(full_df)
    full_df = full_df.drop_duplicates(subset=["dedup_key"]).drop(columns=["dedup_key"]).reset_index(drop=True)
    print(f"[INFO] Deduplicação normalizada: {before_dedup} -> {len(full_df)} registros únicos")

    print("\n=== DISTRIBUIÇÃO ÚNICA POR CATEGORIA (ANTES DO OVERSAMPLING) ===")
    print(full_df["categoria"].value_counts())
    print("\n=== DISTRIBUIÇÃO POR ORIGEM ===")
    print(full_df["origem"].value_counts())
    print(f"\nTotal único consolidado: {len(full_df)} registros")

    # Split estratificado reproduzível ANTES do oversampling (70% Treino | 15% Validação | 15% Teste)
    train_raw_df, temp_df = train_test_split(
        full_df,
        test_size=0.30,
        stratify=full_df["categoria"],
        random_state=RANDOM_STATE,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["categoria"],
        random_state=RANDOM_STATE,
    )

    # Oversampling aplicado SOMENTE no treino (validação e teste permanecem 100% inéditos)
    train_balanced_df = oversample_training_set(train_raw_df)

    train_balanced_df.to_csv("data/processed/train.csv", index=False, encoding="utf-8")
    val_df.to_csv("data/processed/val.csv", index=False, encoding="utf-8")
    test_df.to_csv("data/processed/test.csv", index=False, encoding="utf-8")

    print(
        f"\n[SUCESSO] Partições salvas:\n"
        f"- Treino bruto: {len(train_raw_df)} -> Após Oversampling balanceado: {len(train_balanced_df)} "
        f"({train_balanced_df['categoria'].value_counts().iloc[0]} por classe)\n"
        f"- Validação inédita: {len(val_df)}\n"
        f"- Teste isolado inédito: {len(test_df)}"
    )


if __name__ == "__main__":
    main()
