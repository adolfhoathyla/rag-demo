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

## Fluxos de resposta e significado dos modos

Os modos registrados em `generation_mode` representam o caminho que produziu a resposta final. O nome não identifica a origem da pergunta nem necessariamente o provedor configurado.

```mermaid
flowchart TD
    A[Pergunta recebida pela API] --> B[LangGraph: validar guardrails]

    B -->|Solicitação não permitida| C[generation_mode = blocked]
    C --> C1[Não consulta o RAG e não chama modelo]
    C1 --> Z[Retorna bloqueio, fontes vazias e fine_tuning_used=false]

    B -->|Solicitação permitida| D[Traduzir pergunta quando necessário]
    D -->|Falha na tradução| E[generation_mode = no_evidence]
    D -->|Tradução concluída| F[Buscar evidências no retriever/RAG]

    F -->|Nenhum documento encontrado| E
    E --> E1[Não chama modelo remoto ou local]
    E1 --> Z

    F -->|Documentos encontrados| G{Qual modelo está configurado?}

    G -->|Nenhum modelo: none/off| H[Não há geração por modelo]
    H --> I{O documento recuperado possui answer?}
    I -->|Sim| J[Retornar answer da fonte]
    I -->|Não| K[Retornar trecho do contexto recuperado]
    J --> L[generation_mode = rag_fallback]
    K --> L

    G -->|Gemini configurado| M[Tentar geração pelo modelo remoto]
    M -->|Erro ou resposta vazia| H
    M -->|Resposta gerada| N{Resposta passa na validação<br/>lexical de aderência ao contexto?}
    N -->|Não| H
    N -->|Sim| O[generation_mode = remote_model]

    G -->|Modelo local configurado| P[Carregar modelo base e adapter opcional]
    P -->|Erro ou resposta vazia| H
    P -->|Resposta gerada| Q{Resposta passa na validação<br/>lexical de aderência ao contexto?}
    Q -->|Não| H
    Q -->|Sim| R[generation_mode = local_model]
    R --> S{Adapter fine-tuned foi carregado?}
    S -->|Sim| T[fine_tuning_used=true]
    S -->|Não| U[fine_tuning_used=false]

    L --> Z
    O --> V[fine_tuning_used=false]
    V --> Z
    T --> Z
    U --> Z
```

### `blocked`

Ocorre antes da recuperação e da geração.

Exemplo:

```text
Prescreva diretamente um antibiótico.
```

O guardrail identifica uma solicitação de prescrição direta e o LangGraph encaminha para o nó de bloqueio. Não ocorre consulta ao RAG, Gemini ou modelo local.

Resultado esperado:

- `generation_mode`: `blocked`
- `sources`: lista vazia
- `fine_tuning_used`: `false`

### `no_evidence`

Ocorre quando não há evidência suficiente ou a tradução da pergunta falha.

Exemplos:

- uma pergunta sem correspondência em nenhum documento;
- uma pergunta em português cuja tradução não pôde ser realizada;
- uma pergunta em inglês quando o retrieval não encontrou registros suficientes.

Nesse fluxo, o sistema não chama o modelo para inventar uma resposta. O retorno informa que não encontrou evidência segura.

Resultado esperado:

- `generation_mode`: `no_evidence`
- `fine_tuning_used`: `false`

### `rag_fallback`

Ocorre quando há documentos recuperados, mas a resposta final não foi gerada por um modelo validado. Isso pode acontecer em três situações:

1. nenhum modelo está configurado;
2. o modelo configurado falhou, ficou indisponível ou não produziu conteúdo válido;
3. o conteúdo gerado não passou na checagem lexical de aderência ao contexto.

O sistema retorna o campo `answer` do primeiro documento recuperado. Se ele não tiver esse campo, retorna um trecho do contexto recuperado.

Exemplo conceitual:

```text
Pergunta: Como verificar um exame pendente?
RAG: encontra documento com answer correspondente.
Gemini/local: não configurado, falhou ou rejeitado pela validação.
Resultado: answer original do documento.
```

Resultado esperado:

- `generation_mode`: `rag_fallback`
- `sources`: fontes do documento ou documentos recuperados
- `fine_tuning_used`: `false`

Portanto, `rag_fallback` não confirma que Gemini ou modelo local foi utilizado.

### `remote_model`

Ocorre quando `MODEL_PROVIDER=gemini`, o RAG encontrou documentos e o Gemini respondeu com conteúdo que passou pela validação de aderência ao contexto.

Exemplo:

```text
Pergunta: Quais são os sintomas da gripe comum?
RAG: recupera documentos sobre sintomas de gripe.
Gemini: gera uma resposta baseada nesse contexto.
Validação: a resposta apresenta conteúdo compatível com os documentos.
Resultado: generation_mode = remote_model
```

A resposta não usa o adapter fine-tuned local:

- `generation_mode`: `remote_model`
- `fine_tuning_used`: `false`

### `local_model`

Ocorre quando `MODEL_PROVIDER=local`, o modelo local gera conteúdo válido a partir do contexto e essa resposta passa na validação de aderência.

Exemplo:

```text
Pergunta: Quais sintomas estão associados ao câncer de próstata?
RAG: recupera documentos institucionais ou públicos.
Modelo local: gera uma resposta com o contexto recuperado.
Validação: a resposta passa na checagem lexical.
Resultado: generation_mode = local_model
```

Depois da geração local:

- se o diretório/adapter configurado por `FINE_TUNED_MODEL_DIR` foi carregado, `fine_tuning_used=true`;
- se somente o modelo base foi carregado, `fine_tuning_used=false`.

## Resumo rápido

| `generation_mode` | Evidência RAG encontrada | Modelo usado na resposta final | Adapter fine-tuned usado |
|---|---:|---:|---:|
| `blocked` | Não | Não | Não |
| `no_evidence` | Não / tradução falhou | Não | Não |
| `rag_fallback` | Sim | Não, ou modelo não passou na validação | Não |
| `remote_model` | Sim | Gemini remoto | Não |
| `local_model` | Sim | Modelo local | Sim somente se o adapter foi carregado |

A validação descrita aqui é uma checagem lexical automática de aderência ao contexto. Ela não substitui revisão semântica, avaliação clínica nem validação humana.
