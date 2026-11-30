# Lora 5.0 - Assistente Virtual Hibrida para Denuncias Urbanas

Microsservico independente em **Python (FastAPI)** responsavel pelo processamento de linguagem natural, classificacao automatica calibrada, triagem de prioridade e conducao conversacional para registro e acompanhamento de denuncias urbanas.

---

## 1. Tecnologias Utilizadas

- **API e Servidor Web:** Python 3.14, FastAPI, Uvicorn e Pydantic (validacao estrita de contratos JSON).
- **Machine Learning e NLP:** Scikit-learn (TfidfVectorizer + LinearSVC com Calibracao Platt pos-oversampling, LogisticRegression, MultinomialNB, RandomForestClassifier), NumPy, Pandas, Matplotlib, Seaborn e Joblib.
- **Engenharia de Software e Qualidade:** Pytest e HTTPX (testes assincronos de fluxo ponta a ponta), psutil (monitoramento de memoria) e logging estruturado em JSON.
- **Arquitetura Hibrida:** Combinacao de classificacao supervisionada calibrada (ML), extracao deterministica de entidades via expressoes regulares (NLP), maquina de estados finitos e fallback textual deterministico (com suporte opcional a LLM externo).

---

## 2. Como a Arquitetura Funciona

1. **Classificacao Supervisionada Calibrada (app/nlp/classifier.py):**
   - O texto do cidadao e vetorizado com **TF-IDF** (unigramas e bigramas, `max_features=4000`, `sublinear_tf=True`) e classificado por **SVM Linear Calibrado (LinearSVC + CalibratedClassifierCV, metodo sigmoid)** nas 8 categorias oficiais (*Buracos e danos nas vias*, *Iluminacao publica*, *Coleta de lixo e limpeza urbana*, *Saneamento e esgoto*, *Alagamentos e drenagem*, *Calcadas e acessibilidade*, *Arvores e areas publicas* e *Outros problemas urbanos*).
   - **Limiares Estatisticos Calibrados na Validacao (apos ajuste de prior shift):**
     - **Alta (>= 0,65):** Avanca diretamente para a coleta de detalhes (precisao de **100,00%** nesta faixa no teste isolado, cobrindo 34/90 amostras).
     - **Intermediaria (0,50 a 0,64):** Pede confirmacao explicita da categoria ao usuario antes de prosseguir (cobrindo 22/90 amostras no teste).
     - **Baixa (< 0,50):** Solicita reformulacao do relato; apos 2 tentativas sem sucesso, encaminha para triagem humana (`HUMAN_ESCALATION`, cobrindo 34/90 amostras ambiguas no teste).

2. **Extracao de Entidades e Regras Deterministicas (app/nlp/extractor.py e rules.py):**
   - Extrai automaticamente logradouro/endereco, ponto de referencia, tempo de ocorrencia e codigos de protocolo (`URB-YYYY-XXXX`).
   - Calcula a prioridade sugerida (**Urgente**, **Alta**, **Media** ou **Baixa**) por regras explicitas de risco e categoria, sem depender de modelos generativos.
   - Valida consentimento explicito antes de vincular coordenadas GPS do dispositivo ao rascunho.

3. **Orquestracao e Sessao (app/nlp/orchestrator.py e app/session/manager.py):**
   - Gerencia o estado da conversa em memoria (`GREETING -> CLASSIFYING -> CONFIRMING_CATEGORY -> COLLECTING_DETAILS -> CONFIRMING_REPORT -> CLOSED / TRACKING`).
   - Garante isolamento de sessao por `authenticated_user_id` (retornando HTTP 403 em tentativas de acesso cruzado) e expiracao automatica por TTL.

4. **Pipeline Reproduzivel em Um Comando (ml_pipeline/run_all.py):**
   - Executa em sequencia: consolidacao de dados oficiais + deduplicacao + particao agrupada sem vazamento de template + oversampling exclusivo no treino (`prepare_dataset.py`), benchmark comparativo entre 4 classificadores + calibracao pos-oversampling (`train_compare.py`), calibracao de limiares + avaliacao no teste isolado + analise automatica de erros (`evaluate.py`) e suite de robustez semantica com 30 casos reais.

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
    │   └── processed/      # Particoes agrupadas sem vazamento (train.csv, val.csv, test.csv)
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
- **Executar testes automatizados:** `pytest -v`
- **Contrato para integracao Mobile (Android/Kotlin):** consulte `docs/ANDROID_INTEGRATION.md`.

---

## 5. Evidencias Experimentais e Explicabilidade (XAI)

### Consolidacao, Origem dos Dados e Particionamento Agrupado (759 registros unicos)
- **Fontes Integradas (759 registros unicos apos deduplicacao normalizada, `random_state=42`):**
  - **Central 156 / Emlurb Recife (`560` registros):** Dados publicos oficiais extraidos do Portal de Dados Abertos da Prefeitura do Recife (`recife_156_2026.csv`), amostrados de forma estratificada ate 80 registros unicos por categoria.
  - **Ouvidoria Geral do Recife 2024–2025 (`29` registros):** Registros administrativos reais extraidos das bases publicas `ouvidoria_recife_2024.csv` e `ouvidoria_recife_2025.csv`.
  - **Relatos Naturais Curados (`170` registros):** Exemplos textuais **elaborados manualmente pela equipe (curadoria sintetica controlada)** simulando a linguagem coloquial real dos moradores do Recife nos 8 eixos urbanos (incluindo 32 relatos de *Saneamento e esgoto* e 24 de *Buracos*), criados para suprir a ausencia de texto livre nas bases publicas por restricoes da LGPD.
- **Prevencao Rigorosa de Vazamento (`StratifiedGroupKFold`):** Os registros foram agrupados em **270 grupos estruturais de servico (`service_group`)** antes da divisao para impedir que variacoes do mesmo servico administrativo (ex.: *"Solicitacao de luminarias no bairro X"*) aparecam simultaneamente no treino e na avaliacao:
  - **Treino (`data/processed/train.csv`):** 579 registros brutos -> **704 registros** apos Oversampling estratificado com reposicao aplicado exclusivamente no treino (88 amostras por classe).
  - **Validacao (`data/processed/val.csv`):** **90 registros** de servicos estruturalmente ineditos (selecao de modelo, calibracao Platt pos-oversampling e ajuste dos limiares 0,65 e 0,50).
  - **Teste Isolado (`data/processed/test.csv`):** **90 registros** de servicos estruturalmente ineditos nunca vistos no treinamento ou na calibracao.

### Benchmark Comparativo de Classificadores (Validacao, n = 90)

| Modelo Avaliado | Acuracia | Precisao Macro | Recall Macro | F1-Macro | Latencia Media |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SVM Linear Calibrado (TF-IDF + LinearSVC) [Selecionado]** | **0,8889** | **0,8947** | **0,8638** | **0,8725** | 0,0425 ms/msg |
| **Regressao Logistica (TF-IDF + Calibracao Platt)** | 0,8556 | 0,8686 | 0,8429 | 0,8503 | 0,0385 ms/msg |
| **Multinomial Naive Bayes (TF-IDF + NB)** | 0,7889 | 0,7886 | 0,7671 | 0,7631 | 0,0508 ms/msg |
| **Random Forest (TF-IDF + 50 Arvores)** | 0,7111 | 0,7327 | 0,7066 | 0,7132 | 0,0747 ms/msg |

### Metricas por Categoria no Conjunto de Teste Isolado (Servicos Ineditos, n = 90)

| Categoria Oficial | Precision | Recall | F1-Score | Suporte |
| :--- | :---: | :---: | :---: | :---: |
| **Alagamentos e drenagem** | 0,70 | 0,78 | 0,74 | 9 |
| **Buracos e danos nas vias** | 0,54 | 1,00 | 0,70 | 13 |
| **Calcadas e acessibilidade** | 0,75 | 0,75 | 0,75 | 8 |
| **Coleta de lixo e limpeza urbana** | 0,59 | 0,77 | 0,67 | 13 |
| **Iluminacao publica** | 1,00 | 0,14 | 0,25 | 14 |
| **Outros problemas urbanos** | 0,94 | 0,75 | 0,83 | 20 |
| **Saneamento e esgoto** | 1,00 | 1,00 | 1,00 | 4 |
| **Arvores e areas publicas** | 1,00 | 1,00 | 1,00 | 9 |
| **Acuracia Global** | - | - | **0,7333** | **90** |
| **Media Macro (F1-Macro)** | **0,8147** | **0,7737** | **0,7424** | **90** |
| **Brier Score Multiclasse (Calibracao)** | - | - | **0,3938** | **90** |

> **Nota Metodologica sobre a Avaliacao Agrupada:** O isolamento rigoroso por grupo de servico (`StratifiedGroupKFold`) removeu 100% das ocorrencias de termos especificos de servicos isolados no teste (como *"luminarias"* e *"pintura de meio fio"*), reduzindo a acuracia global para 73,33%. Entretanto, a calibracao pos-oversampling garante **100,00% de precisao na faixa de Alta Confianca (>= 0,65, cobrindo 34/90 amostras)**, retendo os casos ineditos ambigu