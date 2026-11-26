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

2. **Extração de Entidades e Regras Determinísticas (pp/nlp/extractor.py e 
ules.py):**
   * Extrai automaticamente logradouro/endereço, ponto de referência, tempo de ocorrência e códigos de protocolo (URB-YYYY-XXXX).
   * Calcula a prioridade sugerida (**Urgente**, **Alta**, **Média** ou **Baixa**) por regras explícitas de risco e categoria, sem depender de modelos generativos.
   * Valida consentimento explícito antes de vincular coordenadas GPS do dispositivo ao rascunho.

3. **Orquestração e Sessão (pp/nlp/orchestrator.py e pp/session/manager.py):**
   * Gerencia o estado da conversa em memória (GREETING $\rightarrow$ CLASSIFYING $\rightarrow$ CONFIRMING_CATEGORY $\rightarrow$ COLLECTING_DETAILS $\rightarrow$ CONFIRMING_REPORT $\rightarrow$ CLOSED / TRACKING).
   * Garante isolamento de sessão por uthenticated_user_id (retornando HTTP 403 em tentativas de acesso cruzado) e expiração automática por TTL.

4. **Pipeline de Dados e Resultados Experimentais (ml_pipeline/):**
   * Dataset construído a partir de registros públicos reais da **Emlurb/Recife (Central 156)** combinados com relatos curados em linguagem natural (divisão estratificada: **70% Treino, 15% Validação, 15% Teste**; 
andom_state=42).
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


---

## 5. Evidências Experimentais e Explicabilidade (XAI)

Para garantir auditabilidade acadêmica na triagem de denúncias públicas, o classificador supervisionado (`TF-IDF + Regressão Logística`) permite inspecionar os coeficientes ($\beta$) aprendidos por categoria e as métricas detalhadas em dados inéditos.

### Divisão Estratificada do Dataset (384 registros)
* **Treino (`data/processed/train.csv`):** 268 registros (70%)
* **Validação (`data/processed/val.csv`):** 58 registros (15%) — calibração dos limiares de confiança (`0,56` e `0,37`)
* **Teste Isolado (`data/processed/test.csv`):** 58 registros (15%) — avaliação final de generalização

### Métricas por Categoria no Conjunto de Teste (`n = 58`)

| Categoria Oficial | Precision | Recall | F1-Score | Suporte |
| :--- | :---: | :---: | :---: | :---: |
| **Alagamentos e drenagem** | 0,8889 | 0,8889 | 0,8889 | 9 |
| **Buracos e danos nas vias** | 0,8333 | 0,8333 | 0,8333 | 6 |
| **Calçadas e acessibilidade** | 1,0000 | 0,7500 | 0,8571 | 4 |
| **Coleta de lixo e limpeza urbana** | 0,9375 | 0,9375 | 0,9375 | 16 |
| **Iluminação pública** | 0,6364 | 1,0000 | 0,7778 | 7 |
| **Outros problemas urbanos** | 0,6667 | 0,4000 | 0,5000 | 5 |
| **Saneamento e esgoto** | 1,0000 | 1,0000 | 1,0000 | 2 |
| **Árvores e áreas públicas** | 1,0000 | 0,8889 | 0,9412 | 9 |
| **Acurácia Global** | — | — | **0,8621** | **58** |
| **Média Macro (F1-Macro)** | **0,8703** | **0,8373** | **0,8420** | **58** |
| **Média Ponderada (Weighted)** | **0,8757** | **0,8621** | **0,8594** | **58** |

### Parâmetros Explicativos (Principais Pesos da Regressão Logística)

* **Alagamentos e drenagem:** `limpeza de (+1.60)`, `recup de (+1.50)`, `drenagem (+1.42)`, `limpeza (+1.42)`, `galeria (+1.27)`, `de canaleta (+1.24)`
* **Buracos e danos nas vias:** `recapeamento (+1.69)`, `asfaltico (+1.52)`, `recapeamento asfaltico (+1.52)`, `de ruas (+1.40)`, `terraplanagem de (+1.40)`, `terraplanagem (+1.40)`
* **Calçadas e acessibilidade:** `escadaria (+1.77)`, `recuperacao (+1.21)`, `recife (+1.09)`, `escadaria canaleta (+1.02)`, `corrimao (+1.02)`, `de escadaria (+1.02)`
* **Coleta de lixo e limpeza urbana:** `urbana (+1.19)`, `limpeza (+1.16)`, `remocao de (+1.15)`, `remocao (+1.15)`, `via (+1.01)`, `pracas (+0.96)`
* **Iluminação pública:** `luminarias (+1.80)`, `poste (+1.77)`, `circuito (+1.29)`, `implantacao (+1.21)`, `de poste (+1.21)`, `implantacao de (+1.21)`
* **Outros problemas urbanos:** `semaforos (+1.77)`, `manutencao de (+1.60)`, `de semaforos (+1.60)`, `manutencao (+1.42)`, `de manutencao (+1.25)`, `de arrimo (+1.21)`
* **Saneamento e esgoto:** `esgoto (+3.21)`, `de esgoto (+1.93)`, `correndo (+1.07)`, `rede (+1.03)`, `na (+0.91)`, `água (+0.77)`
* **Árvores e áreas públicas:** `arvores (+2.18)`, `de arvores (+2.18)`, `queda (+1.66)`, `arvore (+1.54)`, `arvores no (+1.47)`, `de queda (+1.23)`

Para reproduzir este relatório diretamente a partir do modelo treinado, execute no terminal:

    python ml_pipeline/explain_model.py