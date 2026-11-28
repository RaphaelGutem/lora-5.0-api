# Lora 5.0 - Assistente Virtual Hibrida para Denuncias Urbanas

Microsservico independente em **Python (FastAPI)** responsavel pelo processamento de linguagem natural, classificacao automatica calibrada, triagem de prioridade e conducao conversacional para registro e acompanhamento de denuncias urbanas.

---

## 1. Tecnologias Utilizadas

- **API e Servidor Web:** Python 3.14, FastAPI, Uvicorn e Pydantic (validacao estrita de contratos JSON).
- **Machine Learning e NLP:** Scikit-learn (TfidfVectorizer + LogisticRegression com Calibracao Platt, LinearSVC, MultinomialNB, RandomForestClassifier), NumPy, Pandas, Matplotlib, Seaborn e Joblib.
- **Engenharia de Software e Qualidade:** Pytest e HTTPX (testes assincronos de fluxo ponta a ponta), psutil (monitoramento de memoria) e logging estruturado em JSON.
- **Arquitetura Hibrida:** Combinacao de classificacao supervisionada calibrada (ML), extracao deterministica de entidades via expressoes regulares (NLP), maquina de estados finitos e fallback textual deterministico (com suporte opcional a LLM externo).

---

## 2. Como a Arquitetura Funciona

1. **Classificacao Supervisionada Calibrada (app/nlp/classifier.py):**
   - O texto do cidadao e vetorizado com **TF-IDF** (unigramas e bigramas, sublinear_tf=True) e classificado por **Regressao Logistica com Calibracao Platt (CalibratedClassifierCV, sigmoid)** nas 8 categorias oficiais (*Buracos e danos nas vias*, *Iluminacao publica*, *Coleta de lixo e limpeza urbana*, *Saneamento e esgoto*, *Alagamentos e drenagem*, *Calcadas e acessibilidade*, *Arvores e areas publicas* e *Outros problemas urbanos*).
   - **Limiares Estatisticos Calibrados na Validacao:**
     - **Alta (>= 0,40):** Avanca diretamente para a coleta de detalhes (precisao de 97,25% nesta faixa na validacao).
     - **Intermediaria (0,20 a 0,39):** Pede confirmacao explicita da categoria ao usuario antes de prosseguir.
     - **Baixa (< 0,20):** Solicita reformulacao do relato; apos 2 tentativas sem sucesso, encaminha para triagem humana (HUMAN_ESCALATION).

2. **Extracao de Entidades e Regras Deterministicas (app/nlp/extractor.py e rules.py):**
   - Extrai automaticamente logradouro/endereco, ponto de referencia, tempo de ocorrencia e codigos de protocolo (URB-YYYY-XXXX).
   - Calcula a prioridade sugerida (**Urgente**, **Alta**, **Media** ou **Baixa**) por regras explicitas de risco e categoria, sem depender de modelos generativos.
   - Valida consentimento explicito antes de vincular coordenadas GPS do dispositivo ao rascunho.

3. **Orquestracao e Sessao (app/nlp/orchestrator.py e app/session/manager.py):**
   - Gerencia o estado da conversa em memoria (GREETING -> CLASSIFYING -> CONFIRMING_CATEGORY -> COLLECTING_DETAILS -> CONFIRMING_REPORT -> CLOSED / TRACKING).
   - Garante isolamento de sessao por authenticated_user_id (retornando HTTP 403 em tentativas de acesso cruzado) e expiracao automatica por TTL.

4. **Pipeline Reproduzivel em Um Comando (ml_pipeline/run_all.py):**
   - Executa em sequencia: consolidacao de dados oficiais + deduplicacao + oversampling exclusivo no treino (prepare_dataset.py), benchmark comparativo entre 4 classificadores (train_compare.py), calibracao de limiares + avaliacao no teste isolado + analise automatica de erros (evaluate.py) e teste de robustez semantica com parafrases ineditas.

---

## 3. Estrutura do Projeto

    Lora5.0/
    ├── app/
    │   ├── api/            # Rotas REST (/chat, /session/end, /health) e schemas Pydantic
    │   ├── backend_client/ # Cliente HTTP para o backend principal + MockBackendClient
    │   ├── llm/            # Camada opcional de redacao com fallback deterministico ativo
    │   ├── nlp/            # Classificador ML calibrado, extrator de entidades, regras e orquestrador
    │   ├── observability/  # Logs estruturados em JSON
    │   ├── session/        # Gerenciamento de estado em RAM com TTL e isolamento
    │   ├── config.py       # Configuracoes via variaveis de ambiente
    │   └── main.py         # Inicializacao da aplicacao FastAPI
    ├── data/
    │   ├── raw/            # Bases oficiais (Central 156 Recife 2026, Ouvidoria 2024-2025 e relatos)
    │   └── processed/      # Particoes estratificadas (train.csv, val.csv, test.csv)
    ├── docs/
    │   └── ANDROID_INTEGRATION.md # Contrato JSON e DTOs Kotlin para integracao mobile
    ├── ml_pipeline/        # Preparacao, benchmark de modelos, avaliacao, explicabilidade e run_all.py
    ├── models/             # Modelo calibrado (.joblib), matriz (.png), metricas e analise de erros (.json)
    └── tests/              # Suite de testes automatizados (pytest)

---

## 4. Como Executar Localmente

    # 1. Ativar o ambiente virtual
    .\venv\Scripts\Activate.ps1

    # 2. Instalar dependencias (caso seja um ambiente novo)
    pip install -r requirements.txt

    # 3. Reproduzir todo o pipeline de ML (dados, treino comparativo, avaliacao e robustez)
    python ml_pipeline/run_all.py

    # 4. Iniciar a API REST
    uvicorn app.main:app --port 8000

- **Documentacao interativa (Swagger UI):** http://localhost:8000/docs
- **Executar testes automatizados:** pytest -v
- **Contrato para integracao Mobile (Android/Kotlin):** consulte docs/ANDROID_INTEGRATION.md.

---

## 5. Evidencias Experimentais e Explicabilidade (XAI)

### Consolidacao e Particionamento dos Dados (758 registros unicos)
- **Fontes Integradas:** Central 156 / Emlurb Recife (477), Ouvidoria Geral do Recife 2024-2025 (201) e relatos curados em linguagem natural (80), apos deduplicacao normalizada (random_state=42).
- **Prevencao de Vazamento:** Particao estratificada **70% / 15% / 15%** realizada antes de qualquer reamostragem:
  - **Treino (data/processed/train.csv):** 530 registros brutos -> **976 registros** apos Oversampling estratificado exclusivo no treino (122 amostras por classe).
  - **Validacao (data/processed/val.csv):** **114 registros** ineditos (selecao de modelo e calibracao estatistica dos limiares 0,40 e 0,20).
  - **Teste Isolado (data/processed/test.csv):** **114 registros** ineditos (avaliacao final de generalizacao e auditoria de erros).

### Benchmark Comparativo de Classificadores (Validacao, n = 114)

| Modelo Avaliado | Acuracia | Precisao Macro | Recall Macro | F1-Macro | Latencia Media |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Regressao Logistica (TF-IDF + Calibracao Platt)** | **0,9474** | **0,9494** | **0,9122** | **0,9255** | 0,21 ms/msg |
| **SVM Linear Calibrado (TF-IDF + LinearSVC)** | 0,9386 | 0,9452 | 0,8917 | 0,9116 | 0,24 ms/msg |
| **Random Forest (TF-IDF + 50 Arvores)** | 0,8860 | 0,9081 | 0,8988 | 0,9003 | 0,49 ms/msg |
| **Multinomial Naive Bayes (TF-IDF + NB)** | 0,8947 | 0,8530 | 0,8475 | 0,8470 | 0,02 ms/msg |

### Metricas por Categoria no Conjunto de Teste Isolado (n = 114)

| Categoria Oficial | Precision | Recall | F1-Score | Suporte |
| :--- | :---: | :---: | :---: | :---: |
| **Alagamentos e drenagem** | 0,85 | 1,00 | 0,92 | 11 |
| **Buracos e danos nas vias** | 0,80 | 0,89 | 0,84 | 9 |
| **Calcadas e acessibilidade** | 1,00 | 0,88 | 0,93 | 8 |
| **Coleta de lixo e limpeza urbana** | 1,00 | 0,92 | 0,96 | 26 |
| **Iluminacao publica** | 0,87 | 1,00 | 0,93 | 13 |
| **Outros problemas urbanos** | 1,00 | 0,96 | 0,98 | 26 |
| **Saneamento e esgoto** | 1,00 | 0,67 | 0,80 | 3 |
| **Arvores e areas publicas** | 1,00 | 1,00 | 1,00 | 18 |
| **Acuracia Global** | - | - | **0,9474** | **114** |
| **Media Macro (F1-Macro)** | **0,9391** | **0,9144** | **0,9201** | **114** |
| **Brier Score Multiclasse (Calibracao)** | - | - | **0,1036** | **114** |

### Parametros Explicativos (Principais Pesos da Regressao Logistica)

- **Alagamentos e drenagem:** drenagem (+3.51), limpeza de (+2.09), desobstrucao (+1.93), sobre drenagem (+1.71), limpeza (+1.67), galeria (+1.65)
- **Buracos e danos nas vias:** pavimentacao (+3.68), recapeamento (+2.99), sobre pavimentacao (+2.69), buraco (+2.02), terraplanagem de (+1.77), terraplanagem (+1.77)
- **Calcadas e acessibilidade:** acessibilidade (+3.08), escadaria (+2.64), sobre acessibilidade (+2.17), de escadaria (+1.77), recuperacao (+1.56)
- **Coleta de lixo e limpeza urbana:** coleta (+2.75), lixo (+2.23), capinacao (+2.03), de lixo (+1.89), limpeza urbana (+1.81), sobre capinacao (+1.81)
- **Iluminacao publica:** luminaria (+2.24), luminarias (+2.06), circuito (+2.02), poste (+2.02), iluminacao (+1.76), lampada (+1.64)
- **Outros problemas urbanos:** cttu (+2.42), irregular (+2.03), construcao irregular (+1.69), construcao (+1.69), abandonado (+1.64), cttu sobre (+1.63)
- **Saneamento e esgoto:** saneamento (+4.34), esgoto (+2.87), de esgoto (+2.04), sobre saneamento (+1.87), de saneamento (+1.76), sanear (+1.76)
- **Arvores e areas publicas:** praca (+2.49), poda (+2.17), arvores (+2.17), de arvores (+2.17), parques (+2.15), pracas (+2.07)

### Artefatos de Auditoria Gerados Automaticamente
- models/confusion_matrix.png - Matriz de confusao 8x8 no conjunto de teste isolado.
- models/comparison_report.json - Comparativo completo de metricas e latencia dos 4 algoritmos.
- models/model_metadata.json - Metricas finais, Brier Score e limiares calibrados (0,40 e 0,20).
- models/error_analysis.json - Registro detalhado das 6 amostras mal classificadas no teste para analise qualitativa.
