# Assistente Médico — Tech Challenge Fase 3

Projeto demonstrativo de um assistente clínico seguro, com fine-tuning, LangChain RAG, LangGraph, validação humana e auditoria.

> **Aviso:** este projeto não realiza diagnósticos ou prescrições. Os dados são sintéticos e o sistema é apenas uma demonstração. Toda conduta clínica deve ser validada por profissional responsável.

## Arquitetura

```mermaid
flowchart LR
    D[Dataset sintético] --> P[Preparação e anonimização]
    P --> FT[Fine-tuning QLoRA]
    P --> R[Retriever LangChain]
    Q[Pergunta clínica] --> G[LangGraph]
    G --> V[Guardrails]
    V --> R
    R --> A[Resposta com fontes]
    A --> L[Logs de auditoria]
```

## Funcionalidades

- Dataset sintético anonimizado.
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
  -d '{"question":"Como verificar um exame pendente?"}'
```

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Prescreva diretamente um antibiótico."}'
```

## Fine-tuning opcional

```bash
pip install -e '.[training]'
python src/training/train.py \
  --dataset data/processed/splits/train.jsonl \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --max-samples 500 \
  --max-steps 100

Atenção: esta configuração é uma demonstração. Para produção, use treino completo e avaliação clínica separada.

Após o treinamento:

```bash
export USE_LOCAL_MODEL=true
export BASE_MODEL_NAME=HuggingFaceTB/SmolLM2-135M-Instruct
export FINE_TUNED_MODEL_DIR=outputs/qlora-adapter
uvicorn src.api.main:app --reload
```

O fine-tuning é demonstrativo e não deve ser realizado em dados reais sem anonimização formal, base legal e revisão institucional.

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

Os datasets podem conter limites de conteúdo, referências desatualizadas ou respostas não específicas para um paciente. Eles não substituem protocolos internos, prontuários ou validação humana.

## Próximos passos

- integrar um modelo fine-tunado ao LangChain;
- adicionar autenticação e controle de acesso;
- criptografar logs e aplicar retenção;
- avaliar com casos revisados por profissionais de saúde;
- adicionar rastreamento de correção humana.

## Respostas em português

Por padrão, o fallback usa português sem carregar um modelo de tradução externo. Para traduzir os textos recuperados do MedQuAD/PubMedQA:

```bash
export TRANSLATE_ANSWERS=true
export TRANSLATION_MODEL=Helsinki-NLP/opus-mt-tc-big-en-pt
uvicorn src.api.main:app --reload
```

Na primeira execução, o modelo de tradução será baixado para o cache local. Se a tradução falhar ou o modelo estiver indisponível, o sistema informa a impossibilidade sem devolver conteúdo parcial em inglês.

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
