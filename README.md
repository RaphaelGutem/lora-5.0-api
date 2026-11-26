# Lora 5.0 — Assistente Virtual Híbrida para Denúncias Urbanas

Microsserviço independente em **Python (FastAPI)** responsável pelo processamento de linguagem natural, classificação automática, triagem de prioridade e condução conversacional para registro e acompanhamento de denúncias urbanas.

---

## 1. Tecnologias Utilizadas

* **API e Servidor Web:** Python 3.14, FastAPI, Uvicorn e Pydantic (validação estrita de contratos JSON).
* **Machine Learning e NLP:** Scikit-learn (TfidfVectorizer + LogisticRegression calibrada), NumPy, Pandas e Joblib.
* **Engenharia de Software e Qualidade:** Pytest e HTTPX (testes assíncronos de fluxo ponta a ponta), psutil (monitoramento de memória) e logging estruturado em JSON.
* **Arquitetura Híbrida:** Combinação de classificação supervisionada (ML), extração determinística de entidades via expressões regulares (NLP), máquina de estados finitos e *fallback* textual determinístico (com suporte opcional a LLM externo).

---

## 2. Como a Arquitetura Funciona

1. **Classificação Supervisionada (pp/nlp/classifier.py):**
   * O texto do cidadão é vetorizado com **TF-IDF** (unigramas e bigramas) e classificado por **Regressão Logística** nas 8 categorias oficiais (*Buracos nas vias*, *Iluminação pública*, *Coleta de lixo e limpeza urbana*, *Saneamento e esgoto*, *Alagamentos e drenagem*, *Calçadas e acessibilidade*, *Árvores e áreas públicas* e *Outros problemas urbanos*).
   * **Calibração de Confiança:**
     * **Alta ($\ge 0,56$):** Avança diretamente para a coleta de detalhes.
     * **Intermediária (,37$ a ,55$):** Pede confirmação explícita da categoria ao usuário antes de prosseguir.
     * **Baixa ($< 0,37$):** Solicita reformulação do relato; após 2 tentativas sem sucesso, encaminha para triagem humana (HUMAN_ESCALATION).

2. **Extração de Entidades e Regras Determinísticas (pp/nlp/extractor.py e ules.py):**
   * Extrai automaticamente logradouro/endereço, ponto de referência, tempo de ocorrência e códigos de protocolo (URB-YYYY-XXXX).
   * Calcula a prioridade sugerida (**Urgente**, **Alta**, **Média** ou **Baixa**) por regras explícitas de risco e categoria, sem depender de modelos generativos.
   * Valida consentimento explícito antes de vincular coordenadas GPS do dispositivo ao rascunho.

3. **Orquestração e Sessão (pp/nlp/orchestrator.py e pp/session/manager.py):**
   * Gerencia o estado da conversa em memória (GREETING $\rightarrow$ CLASSIFYING $\rightarrow$ CONFIRMING_CATEGORY $\rightarrow$ COLLECTING_DETAILS $\rightarrow$ CONFIRMING_REPORT $\rightarrow$ CLOSED / TRACKING).
   * Garante isolamento de sessão por uthenticated_user_id (retornando HTTP 403 em tentativas de acesso cruzado) e expiração automática por TTL.

4. **Pipeline de Dados e Resultados Experimentais (ml_pipeline/):**
   * Dataset construído a partir de registros públicos reais da **Emlurb/Recife (Central 156)** combinados com relatos curados em linguagem natural (divisão estratificada: **70% Treino, 15% Validação, 15% Teste**; andom_state=42).
   * No conjunto de teste isolado, o modelo vencedor (TF-IDF + Regressão Logística) alcançou **F1-Macro de 0,8420**, com matriz de confusão exportada em models/confusion_matrix.png.

---

## 3. Estrutura do Projeto

\\\	ext
Lora5.0/
├── app/
│   ├── api/            # Rotas REST (/chat, /session/end, /health) e schemas Pydantic
│   ├── backend_client/ # Cliente HTTP para o backend principal + MockBackendClient
│   ├── llm/            # Camada opcional de redação com fallback determinístico ativo
│   ├── nlp/            # Classificador ML, extrator de entidades, regras e orquestrador
│   ├── observability/  # Logs estruturados em JSON
│   ├── session/        # Gerenciamento de estado em RAM com TTL e isolamento
│   ├── config.py       # Configurações via variáveis de ambiente
│   └── main.py         # Inicialização da aplicação FastAPI
├── docs/
│   └── ANDROID_INTEGRATION.md # Contrato JSON e DTOs Kotlin para integração mobile
├── ml_pipeline/        # Scripts de preparação de dados, treino e avaliação
├── models/             # Artefato treinado (.joblib) e matriz de confusão (.png)
└── tests/              # Suíte de testes automatizados (pytest)
\\\

---

## 4. Como Executar Localmente

\\\powershell
# 1. Ativar o ambiente virtual
.\venv\Scripts\Activate.ps1

# 2. Instalar dependências (caso seja um ambiente novo)
pip install -r requirements.txt

# 3. Iniciar a API REST
uvicorn app.main:app --port 8000
\\\

* **Documentação interativa (Swagger UI):** http://localhost:8000/docs
* **Executar testes automatizados:** pytest -v
* **Contrato para integração Mobile (Android/Kotlin):** consulte docs/ANDROID_INTEGRATION.md.
