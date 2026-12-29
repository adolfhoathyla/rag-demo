from pathlib import Path

from src.rag.assistant import RAGAssistant
from src.rag.retriever import MedicalRetriever


def test_retriever_rejects_unrelated_question():
    retriever = MedicalRetriever(Path("data/processed/combined.jsonl"))
    assert retriever.retrieve("What is the capital of France?", limit=2) == []


def test_retriever_keeps_single_term_medical_query():
    retriever = MedicalRetriever(Path("data/synthetic_medical.jsonl"))
    documents = retriever.retrieve("sepsis", limit=2)
    assert documents
    assert "sepsis" in documents[0].page_content.lower()


def test_assistant_returns_no_evidence_for_unrelated_question():
    assistant = RAGAssistant(Path("data/processed/combined.jsonl"))
    result = assistant.answer("What is the capital of France?")
    assert result["sources"] == []
    assert "enough evidence" in result["answer"].lower()
    assert result["generation_mode"] == "no_evidence"
    assert result["fine_tuning_used"] is False


def test_synthetic_dataset_retrieves_exam_pending_context_without_challenge_pages():
    retriever = MedicalRetriever(Path("data/synthetic_medical.jsonl"))
    documents = retriever.retrieve(
        "How should a pending laboratory test be handled before making a decision?",
        limit=2,
    )
    assert documents
    assert "Complete blood count" in documents[0].page_content
    assert all("document" not in document.metadata for document in documents)


def test_retriever_combines_public_and_additional_synthetic_datasets():
    retriever = MedicalRetriever(
        Path("data/processed/combined.jsonl"),
        additional_dataset_paths=(Path("data/synthetic_medical.jsonl"),),
    )
    documents = retriever.retrieve(
        "How should a pending laboratory test be handled before making a decision?",
        limit=2,
    )
    assert documents
    assert documents[0].metadata["source"] == "Synthetic lab workflow"
    assert "Complete blood count" in documents[0].page_content


def test_assistant_marks_successful_local_generation():
    assistant = RAGAssistant(Path("data/synthetic_medical.jsonl"))
    assistant.language_model = type("Model", (), {
        "generation_mode": "local_model",
        "adapter_loaded": True,
        "generate": lambda self, question, context: (
            "The team should confirm the order, check the laboratory system, "
            "and assess whether there is clinical urgency."
        ),
    })()
    result = assistant.answer(
        "How should a pending laboratory test be handled before making a decision?"
    )
    assert result["generation_mode"] == "local_model"
    assert result["sources"]
    assert result["fine_tuning_used"] is True


def test_assistant_does_not_mark_base_local_model_as_fine_tuned():
    assistant = RAGAssistant(Path("data/synthetic_medical.jsonl"))
    assistant.language_model = type("Model", (), {
        "generation_mode": "local_model",
        "adapter_loaded": False,
        "generate": lambda self, question, context: (
            "The team should confirm the order, check the laboratory system, "
            "and assess whether there is clinical urgency."
        ),
    })()
    result = assistant.answer(
        "How should a pending laboratory test be handled before making a decision?"
    )
    assert result["generation_mode"] == "local_model"
    assert result["fine_tuning_used"] is False


def test_assistant_formats_generated_answer_in_english():
    assistant = RAGAssistant(Path("data/synthetic_medical.jsonl"))
    result = assistant._format_generated_answer(
        "The team should confirm the order and check the laboratory system."
    )
    assert result.startswith("Based on the retrieved sources")
    assert "Human validation is required" in result


def test_assistant_falls_back_when_generation_is_ungrounded():
    assistant = RAGAssistant(Path("data/synthetic_medical.jsonl"))
    assistant.language_model = type("Model", (), {
        "generate": lambda self, question, context: (
            "Pending laboratory testing caused by economic investment systems, "
            "imposed rights, and unrelated determinations."
        ),
    })()
    result = assistant.answer(
        "How should a pending laboratory test be handled before making a decision?"
    )
    assert result["generation_mode"] == "rag_fallback"
    assert "The team should confirm the order" in result["answer"]
    assert "RAG fallback" in result["answer"]
    assert result["sources"] == ["Synthetic lab workflow"]
    assert result["fine_tuning_used"] is False


def test_assistant_translates_portuguese_question_before_retrieval():
    assistant = RAGAssistant(Path("data/processed/combined.jsonl"))
    assistant.query_translator = type("Translator", (), {
        "translate": lambda self, text: "What are the symptoms of prostate cancer?",
    })()
    result = assistant.answer("Quais são os sintomas do câncer de próstata?")
    assert result["sources"]
    assert "prostate" in result["context"].lower()


def test_retriever_keeps_relevant_medical_question():
    retriever = MedicalRetriever(Path("data/processed/combined.jsonl"))
    documents = retriever.retrieve("Quais são os sintomas do câncer de próstata?", limit=2)
    assert documents
    assert "prostate" in documents[0].page_content.lower()


def test_retriever_does_not_return_prostate_for_flu_question():
    retriever = MedicalRetriever(Path("data/processed/combined.jsonl"))
    documents = retriever.retrieve("What are the symptoms of common flu?", limit=5)
    assert documents
    combined = " ".join(document.page_content.lower() for document in documents)
    assert "prostate" not in combined
    assert "flu" in combined or "influenza" in combined


def test_assistant_returns_english_excerpt_when_translation_unavailable():
    assistant = RAGAssistant(Path("data/processed/combined.jsonl"))
    result = assistant.answer("What are the symptoms of common flu?")
    assert "RAG fallback" in result["answer"]
    assert "human validation" in result["answer"].lower()
    assert result["sources"]


def test_assistant_fails_closed_when_question_translation_fails():
    assistant = RAGAssistant(Path("data/processed/combined.jsonl"))
    assistant.query_translator = type("Translator", (), {
        "translate": lambda self, text: "",
    })()
    result = assistant.answer("Quais são os sintomas da gripe comum?")
    assert result["generation_mode"] == "no_evidence"
    assert not result["sources"]
    assert "Não consegui traduzir" in result["answer"]


def test_retriever_loads_challenge_pdf():
    retriever = MedicalRetriever(
        Path("data/processed/combined.jsonl"),
        Path("docs/references/tech-challenge-fase-3.pdf"),
    )
    documents = retriever.retrieve("Quais são os requisitos obrigatórios do Tech Challenge?", limit=5)
    assert documents
    assert any(document.metadata["source"].startswith(("MD:", "PDF:")) for document in documents)


def test_retriever_prioritizes_diabetes_type_2_document():
    retriever = MedicalRetriever(Path("data/processed/combined.jsonl"))
    documents = retriever.retrieve("What's type 2 of diabetes?", limit=5)
    assert documents
    assert documents[0].metadata["source"] == "https://www.nlm.nih.gov/medlineplus/diabetestype2.html"
    assert "With type 2 diabetes" in documents[0].page_content


def test_assistant_translates_answer_to_portuguese_for_portuguese_question():
    assistant = RAGAssistant(Path("data/processed/combined.jsonl"))
    assistant.answer_translator = type("Translator", (), {
        "translate": lambda self, text: "Com base nas fontes consultadas: conteúdo traduzido.",
    })()
    result = assistant._translate_answer(
        "Based on the retrieved sources: translated content.",
        "Qual é o tipo 2 da diabetes?",
    )
    assert result.startswith("Com base nas fontes")


def test_assistant_preserves_english_answer_for_english_question():
    assistant = RAGAssistant(Path("data/processed/combined.jsonl"))
    answer = "Based on the retrieved sources: content."
    result = assistant._translate_answer(answer, "What is type 2 diabetes?")
    assert result == answer


def test_assistant_translates_final_answer_for_portuguese_question():
    assistant = RAGAssistant(Path("data/processed/combined.jsonl"))
    assistant.language_model = None
    assistant.query_translator = type("Translator", (), {
        "translate": lambda self, text: "What is type 2 diabetes?",
    })()
    assistant.answer_translator = type("Translator", (), {
        "translate": lambda self, text: "Com base nas fontes consultadas: conteúdo em português.",
    })()
    result = assistant.answer("O que é diabetes tipo 2?")
    assert "português" in result["answer"]
    assert result["sources"]
