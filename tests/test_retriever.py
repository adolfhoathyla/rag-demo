from pathlib import Path

from src.rag.assistant import RAGAssistant
from src.rag.retriever import MedicalRetriever


def test_retriever_rejects_unrelated_question():
    retriever = MedicalRetriever(Path("data/processed/combined.jsonl"))
    assert retriever.retrieve("Qual é a capital da França?", limit=2) == []


def test_assistant_returns_no_evidence_for_unrelated_question():
    assistant = RAGAssistant(Path("data/processed/combined.jsonl"))
    result = assistant.answer("Qual é a capital da França?")
    assert result["sources"] == []
    assert "evidência" in result["answer"].lower()


def test_assistant_formats_translated_answer_in_portuguese():
    assistant = RAGAssistant(Path("data/processed/combined.jsonl"))
    assistant.translator = type("Translator", (), {
        "translate": lambda self, text: "A prostatite pode causar dor ao urinar.",
    })()
    result = assistant.answer("Quais são os sintomas do câncer de próstata?")
    assert "Com base nas fontes recuperadas" in result["answer"]
    assert "A prostatite pode causar dor ao urinar" in result["answer"]


def test_retriever_keeps_relevant_medical_question():
    retriever = MedicalRetriever(Path("data/processed/combined.jsonl"))
    documents = retriever.retrieve("Quais são os sintomas do câncer de próstata?", limit=2)
    assert documents
    assert "prostate" in documents[0].page_content.lower()


def test_retriever_does_not_return_prostate_for_flu_question():
    retriever = MedicalRetriever(Path("data/processed/combined.jsonl"))
    documents = retriever.retrieve("Quais são os sintomas da gripe comum?", limit=5)
    assert documents
    combined = " ".join(document.page_content.lower() for document in documents)
    assert "prostate" not in combined
    assert "flu" in combined or "influenza" in combined


def test_assistant_returns_english_excerpt_when_translation_unavailable():
    assistant = RAGAssistant(Path("data/processed/combined.jsonl"))
    assistant.translator = None
    result = assistant.answer("Quais são os sintomas da gripe comum?")
    assert "Based on the retrieved sources" in result["answer"]
    assert "Human validation" in result["answer"]
    assert result["sources"]


def test_assistant_prefers_english_over_generic_when_translation_fails():
    assistant = RAGAssistant(Path("data/processed/combined.jsonl"))
    assistant.translator = type("Translator", (), {
        "translate": lambda self, text: "",
    })()
    result = assistant.answer("Quais são os sintomas da gripe comum?")
    assert "Based on the retrieved sources" in result["answer"]
    assert "não consegui traduzir" not in result["answer"].lower()
    assert result["sources"]


def test_retriever_loads_challenge_pdf():
    retriever = MedicalRetriever(
        Path("data/processed/combined.jsonl"),
        Path("docs/references/tech-challenge-fase-3.pdf"),
    )
    documents = retriever.retrieve("Quais são os requisitos obrigatórios do Tech Challenge?", limit=5)
    assert documents
    assert any(document.metadata["source"].startswith(("MD:", "PDF:")) for document in documents)
