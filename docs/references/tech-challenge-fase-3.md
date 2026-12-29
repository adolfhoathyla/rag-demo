# Tech Challenge — Fase 3

> Referência textual reproduzida do PDF oficial: `8IADT - Fase 3 - Tech challenge.pdf`

## Página 1

TECH CHALLENGE — FASE 3

## Página 2

Tech Challenge é o projeto que engloba os conhecimentos obtidos em todas as disciplinas dessa fase. Esta é uma atividade que, a princípio, deve ser desenvolvida em grupo. É importante atentar-se ao prazo de entrega, uma vez que essa atividade é obrigatória, valendo 90% da nota de todas as disciplinas da fase.

### Desafio

Após o sucesso na automação de análises de exames e textos clínicos, o hospital quer avançar para um nível superior de personalização: criar um assistente virtual médico treinado com os dados próprios do hospital, capaz de auxiliar nas condutas clínicas, responder dúvidas de médicos e sugerir procedimentos com base nos protocolos internos.

Além disso, a ideia é organizar fluxos de decisão automatizados e seguros, onde, por exemplo, ao receber informações sobre um paciente, o sistema possa acionar diferentes etapas, como verificar exames pendentes, sugerir tratamentos e emitir alertas para a equipe médica — tudo isso coordenado com LangChain.

### Requisitos obrigatórios — entregas técnicas

1. Fine-tuning de LLM com dados médicos internos.

Realizar o fine-tuning de um modelo LLM, como LLaMA, Falcon ou outro, utilizando:

- Protocolos médicos do hospital;
- Exemplos de perguntas frequentes feitas por médicos;
- Modelos de laudos, receitas e procedimentos internos.

Preparar os dados com técnicas de preprocessing, anonimização e curadoria.

## Página 3

2. Criação de assistente médico com LangChain.

Utilizar o LangChain para:

- Construir um pipeline que integre a LLM customizada;
- Realizar consultas em bases de dados estruturadas, como prontuários e registros;
- Contextualizar as respostas da LLM com informações atualizadas do paciente.

3. Segurança e validação.

- Definir limites de atuação do assistente para evitar sugestões impróprias;
- Nunca prescrever diretamente, sem validação humana;
- Implementar logging detalhado para rastreamento e auditoria;
- Garantir explicabilidade das respostas da LLM, por exemplo, indicando a fonte utilizada.

4. Organização do código.

- Projeto modularizado em Python;
- Instruções completas no README.

### Entregáveis da Fase 3

Repositório Git com:

- Código-fonte do pipeline de fine-tuning;
- Integração com LangChain;
- Fluxos do LangGraph;
- Dataset anonimizado ou conjunto de dados sintéticos;
- Relatório técnico detalhado.

## Página 4

O relatório técnico deve explicar:

- O processo de fine-tuning;
- A descrição do assistente médico criado;
- O diagrama do fluxo LangChain;
- A avaliação do modelo e a análise dos resultados.

### Sugestões de datasets

- PubMedQA: perguntas e respostas clínicas com base em publicações médicas. https://pubmedqa.github.io/
- MedQuAD: conjunto de perguntas e respostas sobre saúde. https://github.com/abachaa/MedQuAD

### Vídeo demonstrativo

Vídeo com até 15 minutos demonstrando:

- Assistente médico;
- Treinamento e funcionamento da LLM personalizada;
- Execução de um fluxo automatizado;
- Resposta a perguntas clínicas contextualizadas;
- Logs e validação das respostas.

## Página 5

Fim do documento original.
