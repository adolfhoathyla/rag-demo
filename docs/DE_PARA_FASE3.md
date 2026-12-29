# De/Para — Tech Challenge Fase 3

**Data da análise:** 28 de dezembro de 2026

**Fonte de requisitos:** [PDF original do Tech Challenge](file:///Users/athyla/Downloads/8IADT%20-%20Fase%203%20-%20Tech%20challenge.pdf)

**Resumo executivo:** o projeto implementa uma demonstração modular de assistente médico com pipeline de dados, fine-tuning opcional com QLoRA/PEFT, RAG com LangChain, roteamento LangGraph, guardrails, fontes nas respostas e auditoria JSONL. Os requisitos principais estão parcialmente atendidos: não há integração com prontuários internos estruturados nem validação clínica institucional. Os dados disponíveis são sintéticos ou públicos; a solução não realiza diagnóstico ou prescrição definitiva.

## Legenda de status

- **Atendido** — implementado e validado por código/testes ou artefatos.
- **Parcial** — existe implementação demonstrativa, mas falta integração, cobertura ou validação exigida pelo desafio.
- **Não identificado** — não foi encontrado no workspace como entrega completa.
- **Não aplicável** — fora do escopo técnico atual da demonstração.

## Mapeamento de requisitos

| Requisito do PDF | Estado atual | Evidências no projeto | Próxima ação |
|---|---|---|---|
| Fine-tuning de LLM com dados médicos internos | **Parcial** | Pipeline QLoRA/PEFT em [`src/training/train.py`](../src/training/train.py); configuração em [`pyproject.toml`](../pyproject.toml); artefato demonstrativo em [`outputs/qlora-adapter-smoke`](../outputs/qlora-adapter-smoke). | Executar treinamento completo com dados hospitalares anonimizados, curados e aprovados, documentando base, parâmetros e versões. |
| Protocolos médicos do hospital | **Não identificado** | O projeto não contém protocolos internos reais. | Incluir somente dados autorizados e anonimizados, com revisão institucional. |
| Exemplos de perguntas frequentes de médicos | **Parcial** | Dados sintéticos em [`data/synthetic_medical.jsonl`](../data/synthetic_medical.jsonl); normalização conjunta em [`src/data/normalize_datasets.py`](../src/data/normalize_datasets.py). | Expandir casos representativos aprovados por profissionais da área. |
| Modelos de laudos, receitas e procedimentos internos | **Não identificado** | Não há base hospitalar estruturada desse tipo no workspace. | Separar e anonimizar modelos internos sob licença, controle de acesso e base legal. |
| Preprocessing, anonimização e curadoria | **Parcial** | Remoção básica de CPF e e-mail em [`src/data/prepare_dataset.py`](../src/data/prepare_dataset.py); limpeza, deduplicação e divisão em [`src/data/normalize_datasets.py`](../src/data/normalize_datasets.py). | Acrescentar verificações de PII, qualidade, duplicatas semânticas, balanceamento e revisão humana. |
| Assistente com LangChain | **Atendido — demonstração** | Construção RAG em [`src/rag/assistant.py`](../src/rag/assistant.py); cliente do modelo em [`src/rag/model_client.py`](../src/rag/model_client.py); retriever em [`src/rag/retriever.py`](../src/rag/retriever.py). | Integrar respostas do modelo fine-tunado ao contexto recuperado e medir qualidade end-to-end. |
| Integração da LLM customizada ao pipeline | **Parcial** | O modelo local e o adapter são carregados opcionalmente em [`src/rag/model_client.py`](../src/rag/model_client.py). | Ativar a integração em ambiente controlado e registrar o modelo, adapter, prompt e resultados usados em cada execução. |
| Consulta a dados estruturados e prontuários | **Não identificado** | A implementação atual usa JSONL em [`data/processed/combined.jsonl`](../data/processed/combined.jsonl) e índice vetorial local em [`chroma_db`](../chroma_db). Não há prontuário ou base clínica estruturada. | Definir interface segura para base de dados autorizada, controle de acesso e consultas por paciente sem exposição indevida. |
| Contextualização por informações atualizadas do paciente | **Não identificado** | O fluxo recebe apenas a pergunta e recupera documentos globais em [`src/graphs/medical_flow.py`](../src/graphs/medical_flow.py). | Implementar contexto de paciente apenas com autorização, consentimento, mascaramento e validação institucional. |
| Sugerir tratamentos/procedimentos com segurança | **Parcial** | O fluxo pode recuperar conteúdo clínico, mas não contém regras específicas de tratamento, prontuário ou fluxo clínico institucional. | Converter protocolos validados em regras explícitas e exigir revisão humana. |
| Nunca prescrever diretamente / validação humana | **Atendido — demonstração** | Regras de bloqueio em [`src/guardrails/policy.py`](../src/guardrails/policy.py); execução por LangGraph em [`src/graphs/medical_flow.py`](../src/graphs/medical_flow.py). | Ampliar padrões de segurança e fazer testes por casos aprovados por profissionais. |
| Logging detalhado para rastreamento e auditoria | **Atendido — demonstração** | Auditoria JSONL em [`src/logging/audit.py`](../src/logging/audit.py) e registros em [`logs/audit.jsonl`](../logs/audit.jsonl). | Adicionar identificação de sessão/usuário, correções humanas, retenção, criptografia e controle de acesso. |
| Explainability com fontes | **Atendido — demonstração** | Respostas incluem `sources` e contexto em [`src/rag/assistant.py`](../src/rag/assistant.py); resposta da API em [`src/api/main.py`](../src/api/main.py). | Mostrar identificadores estáveis, títulos, trechos e versão das fontes em todas as respostas. |
| Projeto modularizado em Python | **Atendido** | Módulos separados para API, dados, avaliação, fluxo, guardrails, logging e RAG em [`src`](../src). | Adicionar interfaces tipadas e configuração centralizada para ambientes. |
| README com instruções completas | **Atendido — parcial** | Instruções em [`README.md`](../README.md), incluindo instalação, dados, API, fine-tuning, avaliação e datasets. | Revisar instruções após cada mudança e incluir arquitetura final, variáveis de ambiente e resultados reais. |

## Entregáveis da Fase 3

| Entrega do PDF | Estado | Evidência | Lacuna |
|---|---|---|---|
| Código-fonte do pipeline de fine-tuning | **Atendido — demonstração** | [`src/training/train.py`](../src/training/train.py) e instruções no [`README.md`](../README.md). | Necessita treinamento completo e relatório dos hiperparâmetros, dataset e custos. |
| Integração com LangChain | **Atendido — demonstração** | [`src/rag/assistant.py`](../src/rag/assistant.py), [`src/rag/retriever.py`](../src/rag/retriever.py) e [`src/rag/vector_store.py`](../src/rag/vector_store.py). | Falta uma integração completa em produção com dados internos e observabilidade. |
| Fluxos do LangGraph | **Atendido** | Grafo explícito em [`src/graphs/medical_flow.py`](../src/graphs/medical_flow.py). | Incluir nós de revisão humana e fluxos adicionais de prontuário/tratamento, se aplicável. |
| Dataset anonimizado ou sintético | **Atendido — demonstração** | [`data/synthetic_medical.jsonl`](../data/synthetic_medical.jsonl), [`data/processed_medical.jsonl`](../data/processed_medical.jsonl) e conjuntos processados em [`data/processed`](../data/processed). | Garantir anonimização formal e governança dos dados públicos ou internos. |
| Explicação do processo de fine-tuning | **Parcial** | Código e README disponíveis. | Criar relatório com método, dados, divisão, hiperparâmetros, hardware, custo e limitações. |
| Descrição do assistente médico criado | **Parcial** | README e arquitetura Mermaid em [`README.md`](../README.md); API em [`src/api/main.py`](../src/api/main.py). | Consolidar limites, casos de uso, responsáveis e processos de escalamento. |
| Diagrama do fluxo LangChain | **Parcial** | Diagrama geral de arquitetura no [`README.md`](../README.md). | Criar diagrama detalhado de recuperação, geração, validação humana e auditoria. |
| Avaliação do modelo e análise dos resultados | **Parcial** | Avaliação simples em [`src/evaluation/evaluate.py`](../src/evaluation/evaluate.py), comparação textual em [`src/evaluation/compare_models.py`](../src/evaluation/compare_models.py) e testes em [`tests`](../tests). | Adicionar métricas robustas, casos adversariais, revisão clínica e resultados versionados. |
| Vídeo de até 15 minutos | **Não identificado** | Nenhum vídeo ou roteiro foi localizado no workspace. | Planejar demonstração de treinamento, fluxo, pergunta clínica, logs e validação humana. |

## Arquitetura implementada

```mermaid
flowchart TD
    Q[Pergunta HTTP] --> API[src/api/main.py]
    API --> LG[LangGraph: validar]
    LG --> R{Solicitação permitida?}
    R -->|Não| BLOCK[Guardrail: bloquear]
    R -->|Sim| RET[Retriever lexical/RAG]
    RET --> IDX[Indexação vetorial opcional]
    IDX --> RET
    RET --> LM[Modelo local opcional + adapter]
    LM --> ANS[Resposta com fontes]
    RET --> ANS
    ANS --> AUD[AuditLogger JSONL]
    BLOCK --> AUD
    AUD --> API
```

Implementação correspondente:

- API: [`src/api/main.py`](../src/api/main.py)
- Orquestração: [`src/graphs/medical_flow.py`](../src/graphs/medical_flow.py)
- Regras clínicas: [`src/guardrails/policy.py`](../src/guardrails/policy.py)
- RAG: [`src/rag/assistant.py`](../src/rag/assistant.py)
- Retriever: [`src/rag/retriever.py`](../src/rag/retriever.py)
- Vetores: [`src/rag/vector_store.py`](../src/rag/vector_store.py) e [`src/rag/build_index.py`](../src/rag/build_index.py)
- Modelo: [`src/rag/model_client.py`](../src/rag/model_client.py)
- Auditoria: [`src/logging/audit.py`](../src/logging/audit.py)

## Dados e artefatos

### Dataset integrado

- Dados normalizados: [`data/processed/combined.jsonl`](../data/processed/combined.jsonl) — 17.359 registros.
- Treino: [`data/processed/splits/train.jsonl`](../data/processed/splits/train.jsonl) — 13.887 registros.
- Validação: [`data/processed/splits/validation.jsonl`](../data/processed/splits/validation.jsonl) — 1.736 registros.
- Teste: [`data/processed/splits/test.jsonl`](../data/processed/splits/test.jsonl) — 1.736 registros.
- Documentos para RAG: [`data/processed/rag_documents.jsonl`](../data/processed/rag_documents.jsonl) — 17.359 registros.
- Dados sintéticos: [`data/synthetic_medical.jsonl`](../data/synthetic_medical.jsonl).
- Dados preparados: [`data/processed_medical.jsonl`](../data/processed_medical.jsonl).

### Datasets citados no PDF

- [PubMedQA](https://pubmedqa.github.io/) — perguntas e respostas clínicas com base em publicações médicas.
- [MedQuAD](https://github.com/abachaa/MedQuAD) — perguntas e respostas sobre saúde.

As fontes originais integradas estão em [`data/raw/MedQuAD`](../data/raw/MedQuAD) e [`data/raw/pubmedqa`](../data/raw/pubmedqa). Os arquivos reais de dados não substituem protocolos internos ou revisão clínica.

### Fine-tuning

- Script de treino: [`src/training/train.py`](../src/training/train.py)
- Adapter demonstrativo: [`outputs/qlora-adapter-smoke`](../outputs/qlora-adapter-smoke)
- Estrutura de checkpoint: [`outputs/qlora-adapter-smoke/checkpoint-5`](../outputs/qlora-adapter-smoke/checkpoint-5)
- Pasta padrão configurada no projeto: [`outputs/qlora-adapter`](../outputs/qlora-adapter)

## Avaliação atual

A suíte automatizada foi executada em 28 de dezembro de 2026:

- Resultado: **11 testes aprovados**.
- Testes de guardrails: [`tests/test_policy.py`](../tests/test_policy.py)
- Testes de fluxo LangGraph: [`tests/test_workflow.py`](../tests/test_workflow.py)
- Testes de recuperação e fallback: [`tests/test_retriever.py`](../tests/test_retriever.py)
- Avaliação clínica demonstrativa: [`src/evaluation/evaluate.py`](../src/evaluation/evaluate.py)
- Comparação textual simplificada: [`src/evaluation/compare_models.py`](../src/evaluation/compare_models.py)

Limitações da avaliação atual:

- `average_reference_overlap` mede apenas sobreposição de tokens, não factualidade.
- Não há métricas padrão de alucinação, cobertura clínica, calibração ou latência.
- Não há conjunto revisado por profissionais de saúde.
- Os testes não comprovam segurança clínica para uso real.

## API

A implementação expõe a documentação interativa em `http://127.0.0.1:8000/docs`.

- Endpoint de saúde: `GET /health`.
- Endpoint principal: `POST /ask`.
- Esquema da API: [`src/api/main.py`](../src/api/main.py).
- Aplicação iniciada pelo exemplo no [`README.md`](../README.md).

## Lacunas prioritárias para a entrega final

1. Substituir ou complementar dados sintéticos/públicos por uma base hospitalar formalmente autorizada.
2. Executar fine-tuning completo e documentar treinamento, avaliação e artefatos.
3. Integrar prontuários ou banco clínico estruturado com autorização, mascaramento e auditoria.
4. Criar fluxo explícito de revisão humana e rastreamento da decisão final.
5. Melhorar a anonimização com validação PII, retenção, criptografia e controle de acesso.
6. Adicionar testes clínicos adversariais e revisão por profissionais responsáveis.
7. Criar relatório técnico completo em PDF ou Markdown com diagramas e resultados.
8. Gravar o vídeo demonstrativo de até 15 minutos.
9. Versionar configuração, dependências e resultados reproduzíveis.

## Plano de validação recomendado

| Área | Evidência mínima | Referência de implementação |
|---|---|---|
| Segurança | Casos de prescrição, diagnóstico definitivo, riscos elevados e prompt injection | [`src/guardrails/policy.py`](../src/guardrails/policy.py), [`tests/test_policy.py`](../tests/test_policy.py) |
| RAG | Recuperação relevante, ausência de evidência, fontes corretas | [`src/rag/retriever.py`](../src/rag/retriever.py), [`src/rag/assistant.py`](../src/rag/assistant.py), [`tests/test_retriever.py`](../tests/test_retriever.py) |
| Fluxo | Bloqueio e recuperação conforme regras LangGraph | [`src/graphs/medical_flow.py`](../src/graphs/medical_flow.py), [`tests/test_workflow.py`](../tests/test_workflow.py) |
| Fine-tuning | Dataset de treino, validação/teste, parâmetros e métricas | [`src/training/train.py`](../src/training/train.py), [`data/processed/splits`](../data/processed/splits) |
| Auditoria | Registro completo de entrada, decisão, resposta e fontes | [`src/logging/audit.py`](../src/logging/audit.py), [`logs/audit.jsonl`](../logs/audit.jsonl) |
| Clínica | Reprovação/aceite pelos responsáveis por protocolo clínico | **Não implementado no workspace** |

## Conclusão

A base técnica do desafio está instalada em nível demonstrativo: há dados, fine-tuning opcional, LangChain RAG, LangGraph, guardrails, fontes, API e auditoria. Os principais pontos que impedem afirmar o atendimento integral são a ausência de dados internos autorizados, integração com prontuários estruturados, avaliação clínica por profissionais, relatório final consolidado e vídeo demonstrativo.

> **Aviso:** o projeto não realiza diagnósticos ou prescrições definitivas. Dados sintéticos e públicos podem conter limitações, referências desatualizadas ou respostas não específicas para um paciente.
