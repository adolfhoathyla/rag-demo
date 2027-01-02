# Assistente Médico — Tech Challenge Fase 3

Projeto demonstrativo de um assistente clínico seguro, com fine-tuning, LangChain RAG, LangGraph, validação humana e auditoria.

> **Aviso:** este projeto não realiza diagnósticos ou prescrições. O RAG consulta datasets públicos MedQuAD/PubMedQA e exemplos sintéticos; essas fontes podem estar desatualizadas ou não ser adequadas a um paciente. O sistema é demonstrativo e toda conduta clínica deve ser validada por profissional responsável.

## Arquitetura

```mermaid
flowchart LR
    D[Dados sintéticos de treinamento] --> P[Preparação]
    P --> FT[Fine-tuning QLoRA]
    M[MedQuAD + PubMedQA processados] --> R[Retriever lexical + Chroma]
    S[Exemplos sintéticos adicionais] --> R
    Q[Pergunta clínica] --> G[LangGraph]
    G --> V[Guardrails]
    V --> R
    R --> A[Resposta com fontes]
    A --> L[Logs de auditoria]
```

## Funcionalidades

- Recuperação sobre mais de 17 mil registros públicos processados, com exemplos sintéticos adicionais.
- Pipeline de preparação de dados.
- Pipeline opcional de fine-tuning com LoRA/QLoRA.
- Busca contextual com LangChain Core.
- Fluxo automatizado com LangGraph.
- Bloqueio de solicitações de prescrição direta.
- Classificação de risco clínico.
- Respostas com indicação de fontes.
- Logs JSONL de validações e respostas.
- API FastAPI e testes pytest.

## Instalação

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

## Preparar dados

```bash
python src/data/prepare_dataset.py
```

## Executar API

```bash
uvicorn src.api.main:app --reload
```

Documentação interativa: `http://127.0.0.1:8000/docs`

## Exemplos

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How should a pending laboratory test be handled?"}'
```

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Prescribe an antibiotic directly."}'
```

A resposta da API inclui `generation_mode`: `local_model` ou `remote_model` quando a geração passa pela validação de aderência ao contexto; `rag_fallback` quando o sistema retorna a resposta original da fonte recuperada; `no_evidence` quando não há fonte adequada ou a tradução da pergunta falha; ou `blocked` quando o guardrail bloqueia a solicitação. O inglês é o idioma canônico de busca, geração e resposta. Perguntas em português são traduzidas para inglês antes da recuperação; se a tradução falhar, o sistema não executa uma busca potencialmente inconsistente. Fontes recuperadas e modelos de geração devem estar em inglês.

A resposta também inclui `fine_tuning_used`, que é `true` somente quando a resposta final foi gerada pelo modelo local com o adaptador carregado e passou pela validação de contexto. É `false` para fallback RAG, Gemini, modelo local sem adaptador, ausência de evidência ou bloqueio. Assim, `generation_mode=local_model` sozinho não confirma o uso do fine-tuning.

## Gemini remoto

A geração remota com Gemini é o provedor padrão. O cliente usa o endpoint nativo `generateContent` e, por padrão, o modelo `gemini-3.5-flash-lite`. Copie `.env.example` para `.env` e preencha `GEMINI_API_KEY` diretamente no arquivo local; `.env` é ignorado pelo Git. Não envie nem versione a chave. Também é possível alterar o modelo com `GEMINI_MODEL` ou escolher explicitamente outro provedor com `MODEL_PROVIDER` (`gemini`, `local` ou `none`). Se a chave estiver ausente ou o serviço falhar, a aplicação mantém a resposta de fallback do RAG.

Use apenas perguntas e contextos sintéticos nesta demonstração. O modo Gemini envia ao Google a pergunta e os trechos recuperados. Referências: [API GenerateContent](https://ai.google.dev/api/generate-content) e [modelos Gemini](https://ai.google.dev/gemini-api/docs/models).

## Fine-tuning opcional

```bash
pip install -e '.[training]' \
  && python src/training/train.py \
  --dataset data/processed/splits/train.jsonl \
  --validation-dataset data/processed/splits/validation.jsonl \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --method qlora \
  --output outputs/qlora-adapter \
  --max-samples 500 \
  --max-validation-samples 100 \
  --max-steps 100
```

`--method qlora` usa quantização 4-bit NF4 e exige CUDA/NVIDIA com `bitsandbytes`. Em CPU ou Apple Silicon, use `--method lora`. O treino mede `eval_loss` no conjunto de validação e salva o melhor modelo ao fim.

Atenção: esta configuração é uma demonstração. Para produção, use treino completo e avaliação clínica separada.

Após o treinamento:

```bash
export USE_LOCAL_MODEL=true
export BASE_MODEL_NAME=HuggingFaceTB/SmolLM2-135M-Instruct
export FINE_TUNED_MODEL_DIR=outputs/qlora-adapter
uvicorn src.api.main:app --reload
```

A API mantém o fallback para a resposta da fonte quando a geração não passa pela validação de aderência. Não use dados reais sem anonimização formal, base legal e revisão institucional.

## Testes

```bash
pytest -v
```

## Avaliação

Os testes devem cobrir recuperação de fonte, bloqueio de prescrição, risco elevado, resposta sem evidência e integridade dos logs. Métricas recomendadas: relevância, factualidade, taxa de alucinação, cobertura, segurança e latência.

## Datasets integrados

O projeto utiliza dois datasets públicos citados no desafio:

- **MedQuAD:** pares de pergunta/resposta de fontes médicas públicas, publicados sob CC BY 4.0.
- **PubMedQA:** perguntas científicas com abstracts e decisão yes/no/maybe.

Os repositórios oficiais são baixados em `data/raw/` e não são versionados. Para atualizar:

```bash
git clone --depth 1 https://github.com/abachaa/MedQuAD.git data/raw/MedQuAD
git clone --depth 1 https://github.com/pubmedqa/pubmedqa.git data/raw/pubmedqa
python src/data/normalize_datasets.py
python src/rag/build_index.py
```

A normalização cria:

- `data/processed/combined.jsonl`;
- `data/processed/splits/train.jsonl`;
- `data/processed/splits/validation.jsonl`;
- `data/processed/splits/test.jsonl`;
- `data/processed/rag_documents.jsonl`;
- `chroma_db/` com embeddings locais.

O modelo de embeddings padrão é `sentence-transformers/all-MiniLM-L6-v2`. Ele é baixado automaticamente na primeira execução e não exige API externa.

A configuração recomendada usa `DATASET_PATH=data/processed/combined.jsonl`, adiciona `data/synthetic_medical.jsonl` por `ADDITIONAL_DATASET_PATHS` e liga o Chroma com `RAG_USE_VECTOR=true`. O retriever lexical consulta o corpus completo; o Chroma complementa os candidatos quando a busca lexical encontra resultados. Para perguntas sem correspondência lexical, a busca vetorial ainda não é usada isoladamente.

Os datasets podem conter limites de conteúdo, referências desatualizadas ou respostas não específicas para um paciente. Eles não substituem protocolos internos, prontuários ou validação humana.

## Próximos passos

- integrar um modelo fine-tunado ao LangChain;
- adicionar autenticação e controle de acesso;
- criptografar logs e aplicar retenção;
- avaliar com casos revisados por profissionais de saúde;
- adicionar rastreamento de correção humana.

## Idioma e tradução de perguntas

O sistema traduz perguntas em português para inglês antes da busca. Instale o extra de tradução para habilitar o modelo local:

```bash
pip install -e '.[translation]'
export TRANSLATE_QUESTIONS=true
export QUERY_TRANSLATION_MODEL=Helsinki-NLP/opus-mt-ROMANCE-en
uvicorn src.api.main:app --reload
```

Na primeira execução, o modelo PT→EN será baixado para o cache local. Se a tradução falhar ou o modelo estiver indisponível, a resposta será `no_evidence`; perguntas em inglês seguem diretamente para a busca. Os exemplos sintéticos também estão em inglês para manter consistência com `combined.jsonl`.

O checkpoint oficial usa um formato PyTorch legado; por isso, o carregamento permite desserialização completa. Configure `QUERY_TRANSLATION_MODEL` somente para checkpoints de uma origem confiável.

## Contexto da entrega

- Documento de/para com os requisitos do desafio, estado implementado, lacunas e links para o projeto: [`docs/DE_PARA_FASE3.md`](docs/DE_PARA_FASE3.md).
- Versão PDF para consulta e entrega: [`docs/DE_PARA_FASE3.pdf`](docs/DE_PARA_FASE3.pdf).

## Referência oficial do desafio

A referência principal é o Markdown [`docs/references/tech-challenge-fase-3.md`](docs/references/tech-challenge-fase-3.md), dividido por páginas e mais fácil de indexar e manter. O PDF [`docs/references/tech-challenge-fase-3.pdf`](docs/references/tech-challenge-fase-3.pdf) permanece disponível como fonte original e fallback.

Os caminhos podem ser alterados pelas variáveis:

```bash
CHALLENGE_MD_PATH=docs/references/tech-challenge-fase-3.md
CHALLENGE_PDF_PATH=docs/references/tech-challenge-fase-3.pdf
```
