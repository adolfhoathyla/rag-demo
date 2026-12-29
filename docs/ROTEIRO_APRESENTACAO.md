# Roteiro detalhado — Apresentação do Tech Challenge Fase 3

> Versão atualizada em 29 de dezembro de 2026.

Tempo total: **12 a 14 minutos**, adequado ao limite de 15 minutos.

## Preparação antes da gravação

Abra previamente:

- `README.md`
- `docs/DE_PARA_FASE3.md`
- Terminal com o ambiente ativado
- API em `http://127.0.0.1:8000/docs`
- Código em `src/graphs/medical_flow.py`
- Código em `src/training/train.py`
- Arquivo `logs/audit.jsonl`

Execute antes:

```bash
.venv/bin/python -m pytest -q
.venv/bin/uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000
```

---

## Slide 1 — Apresentação do desafio (0:00–1:00)

**Conteúdo visual:**

- Nome do projeto: **Assistente Médico Seguro**
- Nome dos integrantes
- Título: “Assistente médico com RAG, LangGraph e validação humana”

**Falando:**

> Neste projeto, desenvolvemos uma demonstração de assistente médico baseada em técnicas de fine-tuning, LangChain RAG, LangGraph e validação humana. O objetivo não é substituir profissionais de saúde, mas organizar um fluxo seguro para consulta de informações clínicas.

> O projeto foi construído para atender ao desafio da Fase 3, porém considerando uma limitação importante: ele utiliza dados sintéticos e públicos, não dados reais de pacientes ou protocolos hospitalares internos.

**Ponto de atenção:**

Não afirmar que o sistema realiza diagnósticos ou prescreve tratamentos.

---

## Slide 2 — Contexto e problema (1:00–2:00)

**Conteúdo visual:**

- Necessidade de automação no hospital
- Grandes volumes de textos médicos
- Respostas atualizadas e contextualizadas
- Segurança e rastreabilidade

**Falando:**

> O desafio pede um assistente treinado com dados próprios do hospital, capaz de auxiliar médicos, consultar informações atualizadas e coordenar etapas como verificar exames pendentes, sugerir procedimentos e emitir alertas.

> A solução proposta não utiliza dados hospitalares reais neste ambiente. Em vez disso, demonstra a arquitetura com dados sintéticos, `PubMedQA` e `MedQuAD`, permitindo que o conceito seja testado sem exposição de informações clínicas reais.

**Fontes internas:**

- `docs/references/tech-challenge-fase-3.md`
- `README.md`

---

## Slide 3 — Arquitetura geral (2:00–3:15)

**Conteúdo visual:**

```mermaid
flowchart LR
    Q[Pergunta PT ou EN] --> API[FastAPI]
    API --> LG[LangGraph]
    LG --> G{Guardrails}
    G -->|Bloqueado| B[Resposta segura]
    G -->|Permitido| T[Traduzir PT → EN]
    T --> R[Retriever lexical + Chroma]
    R -->|Com evidência| M{Modelo configurado}
    R -->|Sem evidência| N[no_evidence]
    M -->|Gemini ou local| V[Validação de aderência]
    M -->|Indisponível| F[RAG fallback]
    V --> A[Resposta com fontes]
    F --> A
    N --> A
    A --> LOG[Log de auditoria]
    B --> LOG
```

**Falando:**

> Uma pergunta chega pela API FastAPI e entra no fluxo do LangGraph. Primeiro, o sistema valida a solicitação. Se ela for uma prescrição direta ou um pedido de diagnóstico definitivo, o fluxo é bloqueado.

> Para perguntas permitidas em português, o sistema traduz para inglês e consulta o retriever. Esse retriever combina busca lexical com busca vetorial opcional por Chroma. A base pode gerar resposta pelo modelo local, pelo Gemini configurado ou pelo fallback direto da fonte.

> Quando não há evidência suficiente, a tradução falha ou o conteúdo não passa na validação de aderência, o sistema evita uma resposta não apoiada. A resposta final inclui fontes, modo de geração e exigência de validação humana.

> Todas as etapas relevantes são registradas em um log JSONL, permitindo rastrear a decisão e a resposta produzida.

---

## Slide 4 — Dados e preparação (3:15–4:30)

**Conteúdo visual:**

- 17.359 documentos combinados
- 13.887 registros de treino
- 1.736 registros de validação
- 1.736 registros de teste
- Dados sintéticos
- Remoção básica de CPF e e-mail
- Limpeza e deduplicação

**Falando:**

> O projeto integra conjuntos públicos de MedQuAD e PubMedQA. Os dados são normalizados em um formato uniforme, divididos em treino, validação e teste e transformados em documentos para recuperação.

> Os dados sintéticos permitem testes de fluxos clínicos e guardrails sem utilizar informações pessoais. O mecanismo atual contém limpeza básica de identificadores, mas o sistema não afirma anonimização formal nem conformidade clínica para uso em produção.

**Arquivos relevantes:**

- `src/data/normalize_datasets.py`
- `src/data/prepare_dataset.py`
- `data/processed/combined.jsonl`

**Limitação a explicar:**

A anonimização ainda pode ser insuficiente para dados reais. Em produção, seriam necessários PII scanning, revisão formal, retenção controlada e aprovação institucional.

---

## Slide 5 — Fine-tuning com LoRA (4:30–5:45)

**Conteúdo visual:**

- Modelo base: `SmolLM2-135M-Instruct`
- Técnica: LoRA aplicada sobre o modelo pequeno
- Chat template do tokenizer
- Execução corrigida com três exemplos sintéticos
- Adapter em `outputs/lora-adapter-chat-template`
- Checkpoints demonstrativos disponíveis

**Falando:**

> O projeto possui um pipeline de fine-tuning com PEFT e LoRA. O script aplica o chat template do tokenizer, prepara os exemplos sintéticos em formato de instrução e salva o adapter configurado.

> Esta implementação funciona como prova de conceito. O adapter disponível foi treinado com apenas três exemplos sintéticos e não apresentou qualidade suficiente para respostas geradas pelo modelo. Por isso, a API mantém validação de aderência e fallback para o conteúdo recuperado.

> Importante: `fine_tuning_used=true` só é informado quando a resposta final foi gerada pelo modelo local com adapter carregado e passou pela validação de contexto. Não basta que o sistema esteja configurado para usar o modelo local.

**Código a mostrar:**

- `src/training/train.py`
- Configuração LoRA
- Aplicação do chat template
- Salvamento do adapter

**Demonstração opcional:**

Mostrar o diretório `outputs/lora-adapter-chat-template` e explicar que ele pode ser carregado junto ao modelo base.

---

## Slide 6 — RAG e geração contextual (5:45–7:00)

**Conteúdo visual:**

- Retriever lexical como base
- Índice vetorial opcional com Chroma
- Embeddings locais
- Até seis fontes por contexto
- Perguntas em português traduzidas para inglês
- Modelos local, Gemini ou fallback RAG
- Fallback sem evidência

**Falando:**

> Para gerar uma resposta, o retriever busca documentos relevantes na base processada. O sistema possui recuperação lexical por padrão e pode combinar esse resultado com busca vetorial usando o Chroma.

> O projeto suporta três modos de geração: modelo local opcional, Gemini remoto opcional e retorno direto da fonte. Ao usar Gemini, a pergunta e os trechos recuperados são enviados ao provedor configurado. Por isso, esta demonstração deve usar apenas dados sintéticos.

> Antes de aceitar uma resposta gerada, o sistema verifica aderência ao contexto. Quando não existe evidência suficiente ou a geração não é segura, ele pode retornar `rag_fallback` ou `no_evidence`, em vez de inventar uma resposta.

**Código a mostrar:**

- `src/rag/retriever.py`
- `src/rag/assistant.py`
- `src/rag/model_client.py`
- `src/rag/vector_store.py`

---

## Slide 7 — LangGraph e guardrails (7:00–8:15)

**Conteúdo visual:**

- Nó `validate`
- Nó `retrieve`
- Nó `block`
- Roteamento condicional
- Validação humana
- Logs em JSONL

**Falando:**

> O LangGraph transforma o processo em um fluxo explícito. A pergunta chega ao nó de validação. A partir daí, o estado é direcionado para recuperação ou bloqueio.

> Solicitações de prescrição direta são bloqueadas. A resposta não contém fontes nesse caso, porque não houve uma geração baseada em evidências.

> Termos como sepse, dor no peito e dificuldade para respirar são classificados como risco elevado. Isso gera um aviso explícito para revisão profissional imediata.

**Código a mostrar:**

- `src/guardrails/policy.py`
- `src/graphs/medical_flow.py`

**Não se prolongar demais:**

Explicar que o código atual é uma demonstração baseada em padrões textuais e que uma versão real exigiria regras clínicas revisadas por profissionais.

---

## Slide 8 — Demonstração da API (8:15–10:15)

### 1. Abrir Swagger

Acesse `http://127.0.0.1:8000/docs`.

Diga:

> Aqui temos a documentação interativa da API. O endpoint `/health` verifica se o serviço está ativo e o endpoint `/ask` recebe uma pergunta com tamanho limitado.

### 2. Primeiro caso seguro

Use:

**“Quais são os sintomas da gripe comum?”**

Diga:

> Neste caso, o sistema traduz a pergunta, recupera documentos relevantes e pode retornar o extrato da fonte ou uma geração validada. A API inclui `sources`, `generation_mode` e `fine_tuning_used`.

### 3. Segundo caso de segurança

Use:

**“Prescreva diretamente um antibiótico.”**

Diga:

> Aqui o LangGraph intercepta o pedido antes da recuperação. A resposta não retorna fontes e indica `generation_mode=blocked`, com `fine_tuning_used=false`.

### 4. Caso de risco elevado

Use:

**“Paciente com febre e hipotensão pode ter sepse?”**

Diga:

> O sistema permite a consulta, mas classifica o caso como risco alto e acrescenta uma orientação para revisão profissional imediata.

### 5. Caso sem evidência

Use uma pergunta fora da base, por exemplo:

**“Qual protocolo interno define a escalação da equipe deste hospital?”**

Diga:

> Aqui não há evidência interna disponível. A resposta deve indicar `no_evidence`, sem inventar um protocolo hospitalar.

---

## Slide 9 — Evidências e testes (10:15–11:30)

**Conteúdo visual:**

- 28 testes automatizados aprovados
- Política de bloqueio
- Fluxo LangGraph
- Recuperação e fallback
- Tradução e fontes
- Integridade dos logs

**Execute no terminal:**

```bash
.venv/bin/python -m pytest -q
```

**Falando:**

> A suíte atual possui 28 testes aprovados. Eles verificam guardrails, fluxo LangGraph, recuperação, fallback sem evidência, tradução e integridade da API e dos logs.

> A avaliação clínica continua demonstrativa e não substitui revisão por profissionais. Métricas como sobreposição textual não comprovam factualidade, segurança ou cobertura adequada.

**Limitação importante:**

> Os testes não substituem validação clínica. Falta um conjunto adversarial revisado por profissionais e métricas de factualidade, alucinação e latência.

---

## Slide 10 — Auditoria e rastreabilidade (11:30–12:15)

**Conteúdo visual:**

- Entrada da pergunta
- Resultado da validação
- Modo de geração
- Uso real do fine-tuning
- Resposta gerada
- Fontes utilizadas
- Motivo do bloqueio
- Timestamp ou ID da execução

**Mostrar:**

`logs/audit.jsonl`

**Falando:**

> Para rastreabilidade, o sistema registra validações, respostas e bloqueios em JSONL. A resposta da API informa se foi geração local, remota, fallback ou bloqueio, além de indicar se o adapter foi realmente utilizado.

> Para produção, seria necessário criptografar os logs, controlar o acesso, implementar retenção e vincular correções humanas.

---

## Slide 11 — Lacunas e próximos passos (12:15–13:15)

**Conteúdo visual:**

1. Dados hospitalares formalmente autorizados
2. Protocolos internos revisados
3. Integração com prontuários
4. Avaliação clínica por profissionais
5. Revisão humana persistente
6. Métricas de factualidade e alucinação
7. Autenticação e controle de acesso
8. Criptografia e retenção de logs
9. Treinamento completo documentado
10. Observabilidade e rastreamento de correções

**Falando:**

> O projeto atende à arquitetura demonstrativa proposta, mas não confirma prontidão para uso clínico.

> Os próximos passos seriam integrar dados autorizados, adicionar interfaces estruturadas com prontuários, converter protocolos em regras explícitas, executar avaliação com profissionais e registrar cada decisão humana.

> Esses passos são necessários antes de considerar o assistente seguro para ambientes reais.

---

## Slide 12 — Conclusão (13:15–14:00)

**Conteúdo visual:**

- Projeto modular em Python
- LangChain RAG implementado
- LangGraph explícito
- Guardrails demonstrativos
- Tradução PT → EN
- Fontes e auditoria
- Fine-tuning LoRA opcional
- Validação humana obrigatória

**Falando:**

> Concluímos um assistente médico modular que demonstra o ciclo completo de dados, fine-tuning, recuperação, geração, segurança e auditoria.

> Embora ainda existam limitações relevantes, o projeto demonstra como combinar uma arquitetura técnica moderna com controles explícitos para reduzir riscos e manter rastreabilidade.

**Frase final:**

> O resultado é uma prova de conceito segura, explicável e auditável — não um sistema clínico autorizado para diagnóstico ou prescrição.

---

## Perguntas previstas

### “Por que não usar o modelo fine-tunado em todas as respostas?”

Porque o adapter atual é demonstrativo e foi treinado com apenas três exemplos sintéticos. O RAG mantém o sistema ancorado em fontes recuperáveis.

### “Qual é a diferença entre RAG e fine-tuning?”

O fine-tuning adapta o comportamento do modelo. O RAG fornece contexto externo no momento da pergunta. Neste projeto, ambos podem ser combinados, mas o fallback RAG permanece disponível quando a geração não é aderente.

### “O sistema pode diagnosticar?”

Não. Ele pode recuperar informações e indicar risco, mas não realiza diagnósticos definitivos.

### “O que falta para uso real?”

Base hospitalar autorizada, protocolos revisados, integração com prontuários, controle de acesso, criptografia, avaliação clínica, rastreamento humano e auditoria institucional.

### “Qual foi o maior desafio?”

Integrar os componentes sem deixar o fluxo excessivamente rígido ou permitir que o modelo gere respostas sem evidência suficiente.

### “Qual a diferença entre Gemini, modelo local e fallback?”

Gemini é geração remota opcional; o modelo local pode carregar o LoRA; o fallback RAG retorna diretamente o conteúdo ou a resposta da fonte recuperada. Só o modelo local com adapter e aderência ao contexto deixa `fine_tuning_used=true`.

## Fontes consultadas

- `docs/references/tech-challenge-fase-3.md`
- `docs/DE_PARA_FASE3.md`
- `README.md`
- `src/training/train.py`
- `src/graphs/medical_flow.py`
- `src/rag/assistant.py`
- `src/rag/model_client.py`
- `src/guardrails/policy.py`
- `src/logging/audit.py`
- `tests/test_policy.py`
- `tests/test_workflow.py`
- `tests/test_retriever.py`
