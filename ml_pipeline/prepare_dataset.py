import os
import re
import unicodedata
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

# Mapeamento oficial dos grupos/serviços da Emlurb (Recife 156) para as 8 categorias da Lora 5.0
SERVICE_TO_CATEGORY = {
    # 1. Buracos e danos nas vias
    "OPERACAO TAPA-BURACO": "Buracos e danos nas vias",
    "RECAPEAMENTO ASFALTICO": "Buracos e danos nas vias",
    "RECUPERACAO DE PAVIMENTO PARALELEPIPEDO": "Buracos e danos nas vias",
    "TERRAPLANAGEM DE RUAS": "Buracos e danos nas vias",
    "RECUPERACAO DE PAVIMENTO EM CONCRETO": "Buracos e danos nas vias",
    # 2. Iluminação pública
    "MANUTENCAO EM LAMPADA APAGADA": "Iluminação pública",
    "ACENDER CIRCUITO": "Iluminação pública",
    "LUMINARIAS": "Iluminação pública",
    "REPOSICAO DE LUMINARIA": "Iluminação pública",
    "IMPLANTACAO DE POSTE": "Iluminação pública",
    "MANUTENCAO DE POSTE": "Iluminação pública",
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
    "INSTALACAO DE PAPELEIRAS": "Coleta de lixo e limpeza urbana",
    "LIMPEZA DE PRACAS": "Coleta de lixo e limpeza urbana",
    # 5. Alagamentos e drenagem
    "LIMPEZA DE GALERIAS E VALETAS": "Alagamentos e drenagem",
    "REPOSICAO TAMPA DE POCO, GALERIAS,MEIO FIO E PRE-MOLDADOS": "Alagamentos e drenagem",
    "RECUP. DE ABATIMENTO GALERIA": "Alagamentos e drenagem",
    "RECUP.DE CANALETAS DE DRENAGEM": "Alagamentos e drenagem",
    "LIMPEZA DE CANALETA": "Alagamentos e drenagem",
    "LIMPEZA DE CANAL": "Alagamentos e drenagem",
    "DESOBSTRUCAO DE BOCA DE LOBO": "Alagamentos e drenagem",
    # 6. Calçadas e acessibilidade
    "RECUPERACAO E MANUTENCAO DAS CALCADAS PUBLICAS DO RECIFE": "Calçadas e acessibilidade",
    "MANUTENCAO RECUPERACAO DE ESCADARIA, CANALETA E CORRIMAO": "Calçadas e acessibilidade",
    "CONSTRUCAO DE RAMPA DE ACESSIBILIDADE": "Calçadas e acessibilidade",
    # 7. Árvores e áreas públicas
    "VISTORIA DE ARVORES": "Árvores e áreas públicas",
    "PODA DE ARVORES": "Árvores e áreas públicas",
    "RECUP.E MANUT. DE PRACA": "Árvores e áreas públicas",
    "QUEDA DE ARVORE": "Árvores e áreas públicas",
    "QUEDA PARCIAL ARVORE": "Árvores e áreas públicas",
    "ERRADICACAO DE ARVORES": "Árvores e áreas públicas",
    "PLANTIO DE ARVORES": "Árvores e áreas públicas",
    # 8. Outros problemas urbanos
    "MANUTENCAO RECUPERACAO EM MUROS DE ARRIMO": "Outros problemas urbanos",
    "REPOSICAO DE PLACAS": "Outros problemas urbanos",
    "MANUTENCAO DE SEMAFOROS": "Outros problemas urbanos",
    "DENUNCIA DE ARBOVIROSES (DENGUE, CHIKUNGUNYA, ZIKA VIRUS)": "Outros problemas urbanos",
}


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    # Anonimização preventiva básica (LGPD)
    text = re.sub(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b", "[CPF]", text)
    text = re.sub(r"\b\(?\d{2}\)?\s?9?\d{4}-?\d{4}\b", "[TELEFONE]", text)
    return text


def normalize_service_key(value: str) -> str:
    if not isinstance(value, str):
        return ""
    nfkd = unicodedata.normalize("NFKD", value.upper().strip())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def load_public_recife_data(filepath: str) -> pd.DataFrame:
    if not os.path.exists(filepath):
        print(f"[AVISO] Arquivo público não encontrado em: {filepath}")
        return pd.DataFrame(columns=["texto", "categoria", "origem"])

    df = pd.read_csv(filepath, encoding="utf-8", sep=";", low_memory=False)
    df["service_norm"] = df["SERVICO_DESCRICAO"].apply(normalize_service_key)
    df["categoria"] = df["service_norm"].map(SERVICE_TO_CATEGORY)
    df = df.dropna(subset=["categoria"]).copy()

    # Extrai termos administrativos únicos e combinações reais de serviço + contexto urbano
    records = []
    for (srv, grp), group_df in df.groupby(["SERVICO_DESCRICAO", "GRUPOSERVICO_DESCRICAO"]):
        cat = group_df["categoria"].iloc[0]
        srv_clean = srv.strip().capitalize()
        grp_clean = grp.strip().capitalize()
        records.append({"texto": srv_clean, "categoria": cat, "origem": "dados_recife_156"})
        records.append({"texto": f"{grp_clean}: {srv_clean}", "categoria": cat, "origem": "dados_recife_156"})

        # Adiciona variações reais de ocorrência por bairro presentes na base oficial (até 6 por serviço)
        bairros = group_df["BAIRRO"].dropna().unique()[:6]
        for bairro in bairros:
            b_clean = str(bairro).strip().title()
            records.append({
                "texto": f"Solicitação de {srv_clean.lower()} no bairro {b_clean}",
                "categoria": cat,
                "origem": "dados_recife_156",
            })

    result = pd.DataFrame(records).drop_duplicates(subset=["texto"])
    print(f"[INFO] Registros extraídos da base pública Recife 156: {len(result)}")
    return result


def main() -> None:
    os.makedirs("data/processed", exist_ok=True)
    recife_df = load_public_recife_data("data/raw/recife_156_2026.csv")

    citizen_path = "data/raw/relatos_cidadao.csv"
    if os.path.exists(citizen_path):
        citizen_df = pd.read_csv(citizen_path, encoding="utf-8")
        print(f"[INFO] Registros carregados de relatos_cidadao.csv: {len(citizen_df)}")
        full_df = pd.concat([recife_df, citizen_df], ignore_index=True)
    else:
        full_df = recife_df

    full_df["texto"] = full_df["texto"].apply(clean_text)
    full_df = full_df[full_df["texto"].str.len() >= 5].copy()
    full_df = full_df.drop_duplicates(subset=["texto"]).reset_index(drop=True)

    print("\n=== DISTRIBUIÇÃO POR CATEGORIA ===")
    print(full_df["categoria"].value_counts())
    print("\n=== DISTRIBUIÇÃO POR ORIGEM ===")
    print(full_df["origem"].value_counts())
    print(f"\nTotal consolidado: {len(full_df)} registros")

    if full_df["categoria"].nunique() < 8:
        print("\n[ATENÇÃO] Ainda faltam categorias (ex.: Saneamento e esgoto) antes do split 70/15/15.")
        full_df.to_csv("data/processed/partial_public_only.csv", index=False, encoding="utf-8")
        return

    # Divisão estratificada reproduzível: 70% Treino | 15% Validação | 15% Teste
    train_df, temp_df = train_test_split(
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

    train_df.to_csv("data/processed/train.csv", index=False, encoding="utf-8")
    val_df.to_csv("data/processed/val.csv", index=False, encoding="utf-8")
    test_df.to_csv("data/processed/test.csv", index=False, encoding="utf-8")
    print(f"\n[SUCESSO] Partições salvas: Treino={len(train_df)}, Validação={len(val_df)}, Teste={len(test_df)}")


if __name__ == "__main__":
    main()
