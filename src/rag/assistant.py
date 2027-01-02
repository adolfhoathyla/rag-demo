import os
import re
import unicodedata
from pathlib import Path

from dotenv import load_dotenv

from .model_client import GeminiLanguageModel, LocalLanguageModel
from .retriever import MedicalRetriever
from .vector_store import load_vector_store

load_dotenv()


class RAGAssistant:
    def __init__(
        self,
        dataset_path: Path,
        vector_directory: Path = Path("chroma_db"),
        additional_dataset_paths: tuple[Path, ...] = (),
    ):
        self.fallback_retriever = MedicalRetriever(
            dataset_path,
            challenge_pdf=Path(os.getenv("CHALLENGE_PDF_PATH", "docs/references/tech-challenge-fase-3.pdf")),
            challenge_md=Path(os.getenv("CHALLENGE_MD_PATH", "docs/references/tech-challenge-fase-3.md")),
            additional_dataset_paths=additional_dataset_paths,
        )
        self.vector_store = None
        provider = os.getenv("MODEL_PROVIDER", "gemini").strip().lower()
        use_local = os.getenv("USE_LOCAL_MODEL", "false").lower() == "true"
        if provider == "gemini":
            self.language_model = GeminiLanguageModel()
        elif provider == "local" or (not provider and use_local):
            self.language_model = LocalLanguageModel()
        elif provider in {"", "none", "off"}:
            self.language_model = None
        else:
            raise ValueError("MODEL_PROVIDER deve ser 'gemini', 'local' ou 'none'.")
        use_vector = os.getenv("RAG_USE_VECTOR", "false").lower() == "true"
        if use_vector and vector_directory.exists():
            try:
                self.vector_store = load_vector_store(vector_directory)
            except Exception:
                self.vector_store = None
        translate_questions = os.getenv("TRANSLATE_QUESTIONS", "true").lower() == "true"
        translate_answers = os.getenv("TRANSLATE_ANSWERS", "true").lower() == "true"
        self.query_translator = PortugueseToEnglishTranslator() if translate_questions else None
        self.answer_translator = EnglishToPortugueseTranslator() if translate_answers else None

    def answer(self, question: str) -> dict:
        portuguese_input = self._looks_portuguese(question)
        search_question = self._translate_question(question)
        translation_failed = search_question is None
        search_question = search_question or ""
        if self.vector_store is not None:
            lexical_documents = self.fallback_retriever.retrieve(search_question, limit=5)
            if not lexical_documents:
                documents = []
            else:
                vector_documents = self.vector_store.similarity_search(search_question, k=3)
                unique = {}
                for document in lexical_documents + vector_documents:
                    identity = document.metadata.get("source", "") + "|" + document.page_content[:120]
                    unique.setdefault(identity, document)
                documents = list(unique.values())[:6]
        else:
            documents = self.fallback_retriever.retrieve(search_question)
        context = "\n\n".join(document.page_content for document in documents)
        sources = list(dict.fromkeys(document.metadata["source"] for document in documents))
        generation_mode = "no_evidence" if not documents else "rag_fallback"
        fine_tuning_used = False
        if not documents:
            if translation_failed:
                answer = (
                    "Não consegui traduzir a pergunta para inglês, portanto não foi possível "
                    "consultar com segurança as fontes disponíveis. Por favor, reformule a pergunta em inglês."
                    if portuguese_input
                    else (
                        "I couldn't translate the question into English, so I couldn't search the "
                        "English-language sources safely. Please rephrase it in English."
                    )
                )
            elif portuguese_input:
                answer = "Não encontrei evidência suficiente na base institucional para responder com segurança."
            else:
                answer = "I couldn't find enough evidence in the source collection to answer safely."
        else:
            generated = ""
            if self.language_model is not None:
                try:
                    generated = self.language_model.generate(search_question, context)
                except RuntimeError:
                    generated = ""

            if generated and self._is_grounded_generation(generated, search_question, context):
                generation_mode = getattr(
                    self.language_model, "generation_mode", "local_model"
                )
                fine_tuning_used = (
                    generation_mode == "local_model"
                    and bool(getattr(self.language_model, "adapter_loaded", False))
                )
                answer = self._format_generated_answer(generated)
            else:
                fallback_document = documents[0]
                source_answer = fallback_document.metadata.get("answer", "").strip()
                if source_answer:
                    sources = [fallback_document.metadata["source"]]
                    answer = self._format_source_answer(source_answer)
                else:
                    answer = self._format_source_answer(context[:1200])
        final_answer = self._translate_answer(answer, question)
        if not portuguese_input:
            final_answer = answer
        return {
            "answer": final_answer,
            "sources": sources,
            "context": context,
            "generation_mode": generation_mode,
            "fine_tuning_used": fine_tuning_used,
        }

    @staticmethod
    def _is_grounded_generation(answer: str, question: str, context: str) -> bool:
        def terms(text: str) -> list[str]:
            normalized = unicodedata.normalize("NFKD", text.lower())
            normalized = normalized.encode("ascii", "ignore").decode()
            return re.findall(r"[a-z0-9]+", normalized)

        ignored = {"a", "an", "and", "for", "from", "of", "or", "the", "this", "that", "to", "with"}
        answer_terms = [term for term in terms(answer) if len(term) > 3 and term not in ignored]
        context_terms = set(terms(context))
        if len(set(answer_terms)) < 3 or not answer_terms:
            return False

        counts = {term: answer_terms.count(term) for term in set(answer_terms)}
        if max(counts.values(), default=0) >= 4:
            return False

        normalized_answer = " ".join(terms(answer))
        normalized_question = " ".join(terms(question))
        if normalized_question and normalized_question in normalized_answer:
            return False

        supported_ratio = len(set(answer_terms) & context_terms) / len(set(answer_terms))
        return supported_ratio >= 0.5

    def _format_generated_answer(self, answer: str) -> str:
        return (
            "Based on the retrieved sources:\n\n"
            f"{answer[:1200]}\n\n"
            "Human validation is required before using this information clinically."
        )

    def _format_source_answer(self, source_answer: str) -> str:
        return (
            "Direct excerpt from the retrieved source (RAG fallback):\n\n"
            f"{source_answer[:1200]}\n\n"
            "Human validation is required before any clinical use."
        )

    def _translate_question(self, question: str) -> str | None:
        if not self._looks_portuguese(question):
            return question
        if self.query_translator is None:
            return None
        translated = self.query_translator.translate(question)
        if not translated or self._looks_portuguese(translated):
            return None
        return translated

    def _translate_answer(self, answer: str, original_question: str) -> str:
        if not self._looks_portuguese(original_question):
            return answer
        if self._looks_portuguese(answer):
            return answer
        if self.answer_translator is None:
            return answer
        translated = self.answer_translator.translate(answer[:1200])
        return translated or answer

    @staticmethod
    def _looks_portuguese(text: str) -> bool:
        normalized = unicodedata.normalize("NFKD", text.lower())
        normalized = normalized.encode("ascii", "ignore").decode()
        tokens = set(re.findall(r"[a-z0-9]+", normalized))
        markers = {
            "como", "deve", "essa", "esse", "esta", "este", "exame", "gripe",
            "nao", "para", "pela", "pelo", "pendente", "por", "qual", "quais",
            "que", "resposta", "seu", "sua", "sintoma", "sintomas", "tratamento",
            "validacao", "voce", "fontes", "clinico", "clinicamente",
        }
        has_portuguese_diacritic = bool(re.search(r"[áàâãéêíóôõúç]", text.lower()))
        return has_portuguese_diacritic or bool(tokens & markers)


class PortugueseToEnglishTranslator:
    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None

    def translate(self, text: str) -> str:
        if not text:
            return text
        try:
            if self._model is None:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                model_name = os.getenv(
                    "QUERY_TRANSLATION_MODEL", "Helsinki-NLP/opus-mt-ROMANCE-en"
                )
                self._tokenizer = AutoTokenizer.from_pretrained(model_name)
                # The official Helsinki-NLP checkpoint uses legacy PyTorch serialization.
                # Only load checkpoints from sources you explicitly trust.
                self._model = AutoModelForSeq2SeqLM.from_pretrained(
                    model_name, weights_only=False
                )

            inputs = self._tokenizer(
                f">>pt<< {text[:2500]}", return_tensors="pt", truncation=True
            )
            output = self._model.generate(**inputs, max_new_tokens=512, no_repeat_ngram_size=3)
            return self._tokenizer.decode(output[0], skip_special_tokens=True).strip()
        except Exception:
            return ""


class EnglishToPortugueseTranslator:
    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None

    def translate(self, text: str) -> str:
        if not text:
            return text
        try:
            if self._model is None:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                model_name = os.getenv("ANSWER_TRANSLATION_MODEL", "Helsinki-NLP/opus-mt-tc-big-en-pt")
                self._tokenizer = AutoTokenizer.from_pretrained(model_name)
                self._model = AutoModelForSeq2SeqLM.from_pretrained(
                    model_name, weights_only=False
                )

            inputs = self._tokenizer(text[:2500], return_tensors="pt", truncation=True)
            output = self._model.generate(**inputs, max_new_tokens=512, no_repeat_ngram_size=3)
            return self._tokenizer.decode(output[0], skip_special_tokens=True).strip()
        except Exception:
            return ""
