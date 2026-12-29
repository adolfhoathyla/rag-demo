import os
import unicodedata
from pathlib import Path

from dotenv import load_dotenv

from .model_client import LocalLanguageModel
from .retriever import MedicalRetriever
from .vector_store import load_vector_store


load_dotenv()


class RAGAssistant:
    def __init__(
        self,
        dataset_path: Path,
        vector_directory: Path = Path("chroma_db"),
    ):
        self.fallback_retriever = MedicalRetriever(
            dataset_path,
            challenge_pdf=Path(os.getenv("CHALLENGE_PDF_PATH", "docs/references/tech-challenge-fase-3.pdf")),
            challenge_md=Path(os.getenv("CHALLENGE_MD_PATH", "docs/references/tech-challenge-fase-3.md")),
        )
        self.vector_store = None
        self.language_model = LocalLanguageModel() if os.getenv("USE_LOCAL_MODEL", "false").lower() == "true" else None
        use_vector = os.getenv("RAG_USE_VECTOR", "false").lower() == "true"
        if use_vector and vector_directory.exists():
            try:
                self.vector_store = load_vector_store(vector_directory)
            except Exception:
                self.vector_store = None
        self.translator = PortugueseTranslator() if os.getenv("TRANSLATE_ANSWERS", "false").lower() == "true" else None

    def answer(self, question: str) -> dict:
        if self.vector_store is not None:
            lexical_documents = self.fallback_retriever.retrieve(question, limit=5)
            if not lexical_documents:
                documents = []
            else:
                vector_documents = self.vector_store.similarity_search(question, k=3)
                unique = {}
                for document in lexical_documents + vector_documents:
                    identity = document.metadata.get("source", "") + "|" + document.page_content[:120]
                    unique.setdefault(identity, document)
                documents = list(unique.values())[:6]
        else:
            documents = self.fallback_retriever.retrieve(question)
        context = "\n\n".join(document.page_content for document in documents)
        sources = list(dict.fromkeys(document.metadata["source"] for document in documents))
        if not documents:
            answer = "Não encontrei evidência suficiente na base institucional para responder com segurança."
        else:
            try:
                answer = ""
                if self.language_model is not None:
                    answer = self.language_model.generate(question, context)

                if answer:
                    translated = (
                        self.translator.translate(answer[:1200])
                        if self.translator is not None
                        else ""
                    )
                    if translated:
                        answer = (
                            "Com base nas fontes recuperadas:\n\n"
                            f"{translated}\n\n"
                            "Esta resposta requer validação humana."
                        )
                    else:
                        answer = (
                            "Based on the retrieved sources:\n\n"
                            f"{answer[:1200]}\n\n"
                            "Human validation is required before using this information clinically."
                        )
                else:
                    translated = (
                        self.translator.translate(context[:1200])
                        if self.translator is not None
                        else ""
                    )
                    if translated:
                        answer = (
                            "Com base nas fontes recuperadas:\n\n"
                            f"{translated}\n\n"
                            "Esta resposta requer validação humana."
                        )
                    else:
                        answer = (
                            "Based on the retrieved sources:\n\n"
                            f"{context[:1200]}\n\n"
                            "Human validation is required before using this information clinically."
                        )
            except RuntimeError:
                translated = (
                    self.translator.translate(context[:1200])
                    if self.translator is not None
                    else ""
                )
                if translated:
                    answer = (
                        "Com base nas fontes recuperadas:\n\n"
                        f"{translated}\n\n"
                        "Esta resposta requer validação humana."
                    )
                else:
                    answer = (
                        "Based on the retrieved sources:\n\n"
                        f"{context[:1200]}\n\n"
                        "Human validation is required before using this information clinically."
                    )
        return {"answer": answer, "sources": sources, "context": context}


class PortugueseTranslator:
    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None

    def translate(self, text: str) -> str:
        if not text:
            return text
        try:
            if self._model is None:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                model_name = os.getenv("TRANSLATION_MODEL", "Helsinki-NLP/opus-mt-tc-big-en-pt")
                self._tokenizer = AutoTokenizer.from_pretrained(model_name)
                self._model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

            inputs = self._tokenizer(text[:2500], return_tensors="pt", truncation=True)
            output = self._model.generate(**inputs, max_new_tokens=512, no_repeat_ngram_size=3)
            return self._tokenizer.decode(output[0], skip_special_tokens=True).strip()
        except Exception:
            return ""
