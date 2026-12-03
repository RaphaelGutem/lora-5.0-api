# Lora 5.0 - Assistente Virtual Hibrida para Denuncias Urbanas

Microsservico independente em **Python (FastAPI)** hospedado em nuvem (**Render**), responsavel pelo processamento de linguagem natural, classificacao automatica calibrada, triagem interna de prioridade e conducao conversacional humanizada para registro e acompanhamento de denuncias urbanas.

- **URL Publica da API (Producao):** `[https://lora-5-0-api.onrender.com](https://lora-5-0-api.onrender.com)`
- **Documentacao Interativa (Swagger UI):** `[https://lora-5-0-api.onrender.com/docs](https://lora-5-0-api.onrender.com/docs)`

> **Nota sobre o ambiente em nuvem (Render Free Tier):** Apos periodos de inatividade, a primeira requisicao enviada para a API pode levar entre **30 e 50 segundos** devido ao *cold start* da instancia. As requisicoes subsequentes respondem em milissegundos.

---

## 1. Tecnologias Utilizadas

- **API, Nuvem e Servidor Web:** Python 3.14, FastAPI, Uvicorn, Pydantic (validacao estrita de contratos JSON) e deploy continuo no **Render** via integracao GitHub.
- **Machine Learning e NLP:** Scikit-learn (`TfidfVectorizer` + `LinearSVC` com Calibracao Platt pos-oversampling, `LogisticRegression`, `MultinomialNB`, `RandomForestClassifier`), NumPy, Pandas, Matplotlib, Seaborn e Joblib.
- **Engenharia de Software e Qualidade:** Pytest e HTTPX (testes assincronos de fluxo ponta a ponta), `psutil` (monitoramento de memoria) e logging estruturado em JSON.
- **Arquitetura Hibrida:** Combinacao de classificacao supervisionada calibrada (ML), normalizacao ortografica deterministica, extracao e validacao de entidades via expressoes regulares (NLP), maquina de estados finitos e fallback textual humanizado (com suporte opcional a LLM externo).

---

## 2. Como a Arquitetura Funciona

1. **Normalizacao Ortografica e Classificacao Supervisionada Calibrada (`app/nlp/classifier.py` e `extractor.py`):**
   - Antes da inferencia, a entrada do cidadao passa por uma camada de **normalizacao linguistica** (`normalize_text`) que remove acentos, padroniza abreviacoes coloquiais (*vc*, *pq*, *qro*) e corrige erros ortograficos frequentes (*"infruestrutura"* -> *"infraestrutura"*, *"burraco"* -> *"buraco"*, *"esgotu"* -> *"esgoto"*), alem de fallback semantico por palavras-chave.
   - O texto normalizado e vetorizado com **TF-IDF** (unigramas e bigramas, `max_features=4000`, `sublinear_tf=True`) e classificado por **SVM Linear Calibrado (`LinearSVC` + `CalibratedClassifierCV`, metodo sigmoid)** nas 8 categorias oficiais (*Buracos e danos nas vias*, *Iluminacao publica*, *Coleta de lixo e limpeza urbana*, *Saneamento e esgoto*, *Alagamentos e drenagem*, *Calcadas e acessibilidade*, *Arvores e areas publicas* e *Outros problemas urbanos*).
   - **Limiares Estatisticos Calibrados na Validacao:**
     - **Alta (`>= 0,65`):** Avanca diretamente para a coleta de localizacao e detalhes.
     - **Intermediaria (`0,50` a `0,64`):** Pede confirmacao natural do tipo de problema ao usuario antes de prosseguir.
     - **Baixa (`< 0,50`):** Solicita esclarecimento; apos 2 tentativas sem sucesso, encaminha para triagem humana (`HUMAN_ESCALATION`).

2. **Blindagem de Entrada, Extracao de Entidades e Regras Internas (`app/nlp/extractor.py` e `rules.py`):**
   - **Filtro Anti-Ruido e Validacao de Campos:** Bloqueia palavroes, entradas sem sentido, repeticoes de caracteres e textos sem vogais na descricao, no endereco, no ponto de referencia e no tempo de ocorrencia, encerrando o atendimento caso o usuario insista em entradas invalidas.
   - **Extracao Deterministica:** Identifica logradouro/bairro, ponto de referencia, tempo de ocorrencia e codigos de protocolo (`URB-YYYY-XXXX`), alem de validar consentimento explicito antes de vincular coordenadas GPS do dispositivo.
   - **Triagem Interna Silenciosa:** Calcula a prioridade sugerida (**Urgente**, **Alta**, **Media** ou **Baixa**) e a categoria oficial internamente no objeto `draft` para consumo do backend, mantendo o dialogo com o cidadao natural e livre de jargoes tecnicos.

3. **Orquestracao e Sessao (`app/nlp/orchestrator.py` e `app/session/manager.py`):**
   - Gerencia o estado da conversa em memoria (`GREETING -> CLASSIFYING -> CONFIRMING_CATEGORY -> COLLECTING_DETAILS -> CONFIRMING_REPORT -> CLOSED / TRACKING`).
   - Garante isolamento de sessao por `authenticated_user_id` (retornando HTTP 403 em tentativas de acesso cruzado) e expiracao automatica por TTL.

4. **Pipeline Reproduzivel em Um Comando (`ml_pipeline/run_all.py`):**
   - Executa em sequencia: consolidacao de dados oficiais (2021–2026) + deduplicacao normalizada + particao agrupada sem vazamento de template + oversampling exclusivo no treino (`prepare_dataset.py`), benchmark comparativo entre 4 classificadores + calibracao pos-oversampling (`train_compare.py`), calibracao de limiares + avaliacao no teste isolado + analise automatica de erros (`evaluate.py`) e suite de robustez semantica com 30 casos reais.

---

## 3. Estrutura do Projeto

```text
Lora5.0/
├── app/
│   ├── api/            # Rotas REST (/chat, /session/end, /health) e schemas Pydantic
│   ├── backend_client/ # Cliente HTTP para o backend principal + MockBackendClient
│   ├── llm/            # Camada opcional de redacao com fallback deterministico ativo
│   ├── nlp/            # Classificador ML calibrado, normalizador, extrator, regras e orquestrador
│   ├── observability/  # Logs estruturados em JSON
│   ├── session/        # Gerenciamento de estado em RAM com TTL e isolamento
│   ├── config.py       # Configuracoes via variaveis de ambiente
│   └── main.py         # Inicializacao da aplicacao FastAPI
├── data/
│   ├── raw/            # Bases oficiais (Central 156 Recife 2026, Ouvidoria 2021-2025 e relatos)
│   └── processed/      # Particoes agrupadas sem vazamento (train.csv, val.csv, test.csv)
├── docs/
│   └── ANDROID_INTEGRATION.md # Contrato JSON e DTOs Kotlin para integracao mobile
├── ml_pipeline/        # Preparacao, benchmark de modelos, avaliacao, explicabilidade e run_all.py
├── models/             # Modelo calibrado (.joblib), matriz (.png), metricas e analise de erros (.json)
└── tests/              # Suite de testes automatizados (pytest)
```

---

## 4. Como Executar Localmente e Rodar os Testes

### Inicializacao do Ambiente e Servidor

```powershell
# 1. Ativar o ambiente virtual (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# 2. Instalar dependencias (caso seja um ambiente novo)
pip install -r requirements.txt

# 3. Reproduzir todo o pipeline de ML (dados, treino comparativo, avaliacao e robustez)
python ml_pipeline/run_all.py

# 4. Iniciar a API REST localmente
uvicorn app.main:app --port 8000
```

- **Documentacao interativa local (Swagger UI):** http://localhost:8000/docs
- **Contrato para integracao Mobile (Android/Kotlin):** consulte `docs/ANDROID_INTEGRATION.md`.

### Suite de Testes, Calibracao e Explicabilidade (XAI)

```powershell
# 1. Executar os testes automatizados de fluxo conversacional e protocolos (Pytest)
python -m pytest -v

# 2. Avaliar calibracao (Brier Score), limiares de confianca e robustez semantica (30 casos)
python ml_pipeline/evaluate.py

# 3. Gerar relatorio de explicabilidade (XAI), matriz de confusao e pesos TF-IDF por categoria
python ml_pipeline/explain_model.py
```

- **Validacao ponta a ponta homologada:**
  - Fluxo conversacional completo com normalizacao de erros de digitacao (*"infruestrutura"*), coleta guiada de endereco, referencia, tempo de ocorrencia, geracao de protocolo (`URB-YYYY-XXXX`) e consulta de andamento.
  - Blindagem ativa contra entradas abusivas, palavroes e textos sem sentido tanto na abertura do relato quanto na coleta de localizacao.
  - Encaminhamento para triagem humana (`HUMAN_ESCALATION`) em relatos ambiguos apos tentativas de esclarecimento.

---

## 5. Evidencias Experimentais e Explicabilidade (XAI)

### Consolidacao, Origem dos Dados e Particionamento Agrupado (977 registros unicos)
- **Fontes Integradas (977 registros unicos apos deduplicacao normalizada, `random_state=42`):**
  - **Central 156 / Emlurb Recife (`560` registros):** Dados publicos oficiais extraidos do Portal de Dados Abertos da Prefeitura do Recife (`recife_156_2026.csv`), amostrados de forma estratificada ate 80 registros unicos por categoria.
  - **Ouvidoria Geral do Recife 2021–2025 (`247` registros unicos):** Registros administrativos reais extraidos das bases publicas oficiais de manifestacoes na Ouvidoria do Municipio do Recife (`2021`, `2022`, `2023`, `2024` e `2025`).
  - **Relatos Naturais Curados (`170` registros):** Exemplos textuais simulando a linguagem coloquial real dos moradores do Recife nos 8 eixos urbanos, criados para complementar os registros administrativos oficiais.
- **Prevencao Rigorosa de Vazamento (`StratifiedGroupKFold`):** Os registros foram agrupados em **488 grupos estruturais de servico (`service_group`)** antes da divisao para impedir que variacoes do mesmo servico administrativo aparecam simultaneamente no treino e na avaliacao:
  - **Treino (`data/processed/train.csv`):** 738 registros brutos -> **880 registros** apos Oversampling estratificado com reposicao aplicado exclusivamente no treino (110 amostras por classe).
  - **Validacao (`data/processed/val.csv`):** **110 registros** de servicos estruturalmente ineditos (selecao de modelo, calibracao Platt pos-oversampling e ajuste dos limiares `0,65` e `0,50`).
  - **Teste Isolado (`data/processed/test.csv`):** **129 registros** de servicos estruturalmente ineditos nunca vistos no treinamento ou na calibracao.

### Benchmark Comparativo de Classificadores (Validacao, n = 110)

| Modelo Avaliado | Acuracia | Precisao Macro | Recall Macro | F1-Macro | Latencia Media |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SVM Linear Calibrado (TF-IDF + LinearSVC) [Selecionado]** | **0,9545** | **0,8490** | **0,8448** | **0,8449** | 0,0944 ms/msg |
| **Regressao Logistica (TF-IDF + Calibracao Platt)** | 0,9273 | 0,8202 | 0,8232 | 0,8171 | 0,1423 ms/msg |
| **Multinomial Naive Bayes (TF-IDF + NB)** | 0,8364 | 0,7458 | 0,7517 | 0,7390 | 0,0790 ms/msg |
| **Random Forest (TF-IDF + 50 Arvores)** | 0,6909 | 0,6277 | 0,6089 | 0,6017 | 0,2502 ms/msg |

### Metricas por Categoria no Conjunto de Teste Isolado (Servicos Ineditos, n = 129)

| Categoria Oficial | Precision | Recall | F1-Score | Suporte |
| :--- | :---: | :---: | :---: | :---: |
| **Alagamentos e drenagem** | 0,39 | 0,83 | 0,54 | 18 |
| **Buracos e danos nas vias** | 0,62 | 0,89 | 0,73 | 18 |
| **Calcadas e acessibilidade** | 0,00 | 0,00 | 0,00 | 24 |
| **Coleta de lixo e limpeza urbana** | 1,00 | 0,88 | 0,94 | 17 |
| **Iluminacao publica** | 0,80 | 0,31 | 0,44 | 13 |
| **Outros problemas urbanos** | 0,76 | 0,94 | 0,84 | 17 |
| **Saneamento e esgoto** | 0,83 | 1,00 | 0,91 | 5 |
| **Arvores e areas publicas** | 0,94 | 0,94 | 0,94 | 17 |
| **Acuracia Global** | - | - | **0,6744** | **129** |
| **Media Macro (F1-Macro)** | **0,6683** | **0,7243** | **0,6672** | **129** |
| **Brier Score Multiclasse (Calibracao)** | - | - | **0,5586** | **129** |

> **Nota Metodologica sobre o Isolamento de Servicos (`StratifiedGroupKFold`):** Como o particionamento impede vazamento de templates administrativos entre treino e teste, 100% das ocorrencias do servico *"Solicitacao de limpeza de escadarias"* ficaram isoladas na particao de teste de *Calcadas e acessibilidade*, fazendo com que o modelo associasse o radical *"limpeza"* a drenagem/limpeza urbana naquela fatia especifica. Em relatos coloquiais reais de calcadas e acessibilidade, o classificador mantem desempenho consistente na suite de robustez semantica.

- **Explicabilidade (XAI) e Pesos Semanticos:** Os principais termos aprendidos pelo modelo refletem diretamente cada dominio urbano (*esgoto* `2.52`, *acessibilidade* `2.07`, *drenagem* `1.98`, *poste* `1.76`, *lixo* `1.65`, *buraco* `1.60`, *infraestrutura* `1.48`, *poda* `1.42`).
- **Robustez Semantica em Linguagem Coloquial:** Na bateria de avaliacao com girias, abreviacoes e erros de digitacao, o pipeline alcancou **83,33% de acerto (25/30 casos)** na suite estendida e **90,00% (9/10 casos)** nas parafrases ineditas, mantendo latencia inferior a **0,1 ms por mensagem**.