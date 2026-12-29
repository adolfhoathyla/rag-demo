# Fluxo de pergunta, RAG e Gemini

Este diagrama descreve o comportamento do código atual. A configuração ativa pode mudar por variáveis de ambiente; confira o `.env` local antes de cada execução. **Não coloque chaves de API neste documento.**

## Visão rápida

```mermaid
flowchart TD
    U[Usuário envia question] --> API[FastAPI POST /ask]
    API --> LG[LangGraph: validate_request]
    LG -->|bloqueada| B[Resposta blocked; encerra]
    LG -->|permitida| T[Traduzir pergunta PT para EN quando necessário]
    T -->|falha| NE[Mensagem sem evidência; no_evidence]
    T --> R[Retriever lexical: corpus público + sintético]
    R -->|documentos encontrados| VEC[Chroma complementa candidatos lexicais]
    VEC --> C[Montar contexto com textos recuperados]
    R -->|nenhum documento| NE[Mensagem sem evidência; no_evidence]
    C --> G[Gemini recebe instrução + contexto + question]
    G --> V{Geração passa na checagem lexical de aderência?}
    V -->|sim| A[Resposta do Gemini; remote_model]
    V -->|não ou erro| F[Resposta original do primeiro documento; rag_fallback]
    A --> AUD[Auditoria e retorno da API com sources]
    F --> AUD
    B --> AUD
    NE --> AUD
```

## O que está ativo neste momento

- A busca lexical principal usa `data/processed/combined.jsonl` (17.359 registros nesta versão) e acrescenta os 3 exemplos sintéticos em inglês de `data/synthetic_medical.jsonl`, conforme [`DATASET_PATH` e `ADDITIONAL_DATASET_PATHS` no .env](../.env#L2-L3).
- Perguntas em português são convertidas para inglês antes da busca. O inglês é usado no retrieval, no contexto enviado ao modelo e na resposta; falha de tradução termina em `no_evidence` ([normalização da pergunta](../src/rag/assistant.py#L143-L165)).
- O índice vetorial está ligado por `RAG_USE_VECTOR=true` ([configuração](../.env#L6)). A recuperação combina os candidatos lexicais do [`MedicalRetriever.retrieve()`](../src/rag/retriever.py#L64) com até três resultados vetoriais do Chroma; a busca vetorial só é consultada quando a busca lexical encontra ao menos um documento ([combinação no assistente](../src/rag/assistant.py#L38-L59)).
- O provedor está configurado como Gemini e o modelo como `gemini-3.5-flash-lite` ([configuração](../.env#L6-L7)).
- Os datasets em `data/raw/` não são lidos diretamente durante cada pergunta. Eles são normalizados antes para `data/processed/combined.jsonl` e `data/processed/rag_documents.jsonl` pelo pipeline em [`normalize_datasets.py`](../src/data/normalize_datasets.py#L99). O índice opcional é montado por [`build_index.py`](../src/rag/build_index.py#L1).
- O workflow lê `DATASET_PATH` e `ADDITIONAL_DATASET_PATHS` ao iniciar ([MedicalWorkflow](../src/graphs/medical_flow.py#L19-L31)). O arquivo `data/processed/combined.jsonl` e o índice Chroma devem ser gerados pelo pipeline documentado no README.

## Etapas no código

1. **Entrada HTTP:** `POST /ask` pega o campo `question` ([`ask()`](../src/api/main.py#L31)).
2. **Validação/roteamento:** LangGraph chama `validate_request`; se a política não permite, encaminha para `blocked`; caso contrário segue para recuperação ([validação](../src/graphs/medical_flow.py#L27-L30), [roteamento](../src/graphs/medical_flow.py#L49-L59)).
3. **Tradução e recuperação:** `RAGAssistant.answer()` converte perguntas identificadas como português para inglês e consulta os datasets configurados; se o índice vetorial estiver ligado e a busca lexical encontrar candidatos, combina resultados lexicais e até três resultados do Chroma ([normalização](../src/rag/assistant.py#L49-L65)).
4. **Sem resultados:** devolve `no_evidence`. O Gemini não é chamado quando não há documentos ou a tradução da pergunta falha ([tratamento sem documentos](../src/rag/assistant.py#L66-L75)).
5. **Com resultados:** monta `context` com os textos recuperados e chama o cliente escolhido com a pergunta canônica em inglês ([montagem e chamada](../src/rag/assistant.py#L70-L81)).
6. **Payload Gemini:** `GeminiLanguageModel.generate()` envia `SYSTEM_PROMPT`, o texto de contexto e a pergunta para o endpoint `generateContent` ([instrução do sistema](../src/rag/model_client.py#L5-L9), [payload e chamada](../src/rag/model_client.py#L93-L139)). A chave fica no cabeçalho HTTP e não deve ser impressa nem versionada.
7. **Resposta/fallback:** a resposta gerada passa por uma checagem lexical de aderência. Se passar, o modo é `remote_model`; se não, retorna o campo `output` do primeiro documento quando disponível e marca `rag_fallback` ([checagem/fallback](../src/rag/assistant.py#L77-L94), [heurística](../src/rag/assistant.py#L101-L128)). Essa checagem não é avaliação semântica nem clínica.
8. **Auditoria/API:** o workflow registra validação, resposta, `generation_mode` ou bloqueio e retorna estado à API ([auditoria e retorno do workflow](../src/graphs/medical_flow.py#L27-L57), [resposta da API](../src/api/main.py#L31-L39)).

## Exemplo do que vai ao Gemini

Em uma chamada com evidência, o corpo é conceitualmente equivalente a:

- `systemInstruction`: instrução para responder em inglês, concisamente, só com base no contexto, sem diagnóstico ou prescrição direta e exigindo validação humana;
- `contents[0].parts[0].text`: `Context:` seguido pelos textos recuperados; depois `Question:` e a pergunta canônica em inglês;
- `generationConfig`: temperatura baixa e limite de saída.

Com `no_evidence`, esse payload **não é enviado**. Com solicitação bloqueada, também não há chamada ao Gemini.

## Importante para interpretar a demonstração

O corpus público processado amplia a cobertura em relação aos três exemplos sintéticos, mas contém respostas em inglês e referências que podem estar desatualizadas ou não ser apropriadas a um paciente. A busca lexical usa correspondência simples e a busca vetorial atual não é consultada quando nenhum candidato lexical é encontrado; portanto, a recuperação ainda precisa ser avaliada com perguntas representativas e revisão humana.

O Gemini atual é um modelo remoto pronto: ele não carrega o adapter LoRA local. Portanto, essa integração demonstra Gemini + RAG, mas não equivale a integrar ao Gemini o fine-tuning local.
