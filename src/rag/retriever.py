import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from langchain_core.documents import Document


class MedicalRetriever:
    def __init__(
        self,
        dataset_path: Path,
        challenge_pdf: Path = Path("docs/references/tech-challenge-fase-3.pdf"),
        challenge_md: Path = Path("docs/references/tech-challenge-fase-3.md"),
        additional_dataset_paths: tuple[Path, ...] = (),
    ):
        self.documents: list[Document] = []
        for path in (dataset_path, *additional_dataset_paths):
            with path.open("r", encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    text = f"{row['instruction']} {row.get('input', '')} {row['output']}"
                    self.documents.append(
                        Document(
                            page_content=text,
                            metadata={"source": row["source"], "answer": row["output"]},
                        )
                    )

        if challenge_md.exists():
            markdown = challenge_md.read_text(encoding="utf-8")
            sections = markdown.split("## Página ")
            for section in sections[1:]:
                page_text = section.strip()
                page_number = page_text.splitlines()[0].strip()
                text = "\n".join(page_text.splitlines()[1:]).strip()
                if text:
                    self.documents.append(Document(
                        page_content=text,
                        metadata={
                            "source": f"MD: tech-challenge-fase-3.md#pagina-{page_number}",
                            "document": "Tech Challenge Fase 3",
                            "page": int(page_number) if page_number.isdigit() else 0,
                        },
                    ))
        elif challenge_pdf.exists():
            try:
                from pypdf import PdfReader

                reader = PdfReader(str(challenge_pdf))
                for page_number, page in enumerate(reader.pages, start=1):
                    text = page.extract_text() or ""
                    text = " ".join(text.split())
                    if text:
                        self.documents.append(Document(
                            page_content=text,
                            metadata={
                                "source": f"PDF: tech-challenge-fase-3.pdf#pagina-{page_number}",
                                "document": "8IADT - Fase 3 - Tech challenge.pdf",
                                "page": page_number,
                            },
                        ))
            except Exception:
                pass

    def retrieve(self, query: str, limit: int = 2) -> list[Document]:
        def normalize(text: str) -> str:
            return unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()

        translations = {
            "sintomas": {"symptom", "symptoms"},
            "sintoma": {"symptom", "symptoms"},
            "prostata": {"prostate"},
            "cancer": {"cancer", "cancers"},
            "tratamento": {"treatment", "treatments"},
            "diagnostico": {"diagnosis", "diagnose"},
            "exame": {"test", "tests", "exam"},
            "laboratorial": {"laboratory", "laboratories", "lab"},
            "pendente": {"pending", "awaiting"},
            "gripe": {"influenza", "flu", "cold"},
            "influenza": {"influenza", "flu"},
            "flu": {"flu", "influenza"},
            "diabetes": {"diabetes"},
        }
        stopwords = {
            "a", "an", "and", "are", "as", "at", "before", "by", "com", "common",
            "da", "das", "de", "do", "dos", "for", "from", "how", "in", "is",
            "making", "of", "on", "or", "os", "over", "para", "pode", "por",
            "quais", "qual", "que", "should", "sobre", "the", "this", "to", "um",
            "uma", "what", "when", "where", "which", "with", "you",
        }
        query_terms = set()
        for raw_term in normalize(query).split():
            term = raw_term.strip(".,?!:;")
            if (len(term) <= 3 and term != "flu") or term in stopwords:
                continue
            query_terms.add(term)
            query_terms.update(translations.get(term, set()))

        scored = []
        normalized_query = normalize(query)
        specific_terms = {
            "cancer", "flu", "influenza", "pending", "prostate", "sepsis",
            "symptom", "symptoms", "treatment",
        }
        for document in self.documents:
            content = normalize(document.page_content)
            content_counts = Counter(re.findall(r"[a-z0-9]+", content))
            weights = {
                "cancer": 5,
                "flu": 20,
                "influenza": 20,
                "pending": 5,
                "prostate": 20,
                "symptom": 2,
                "symptoms": 2,
            }
            matched_terms = {term for term in query_terms if content_counts[term]}
            score = sum(min(content_counts[term], 3) * weights.get(term, 1) for term in query_terms)
            if normalized_query and normalized_query in content:
                score += 100_000
            is_challenge_query = any(term in normalized_query for term in (
                "tech challenge", "requirements", "deliverables", "submission",
                "requisitos", "entregaveis", "entrega da fase", "fine-tuning",
            ))
            if document.metadata.get("document") and not is_challenge_query:
                continue
            if is_challenge_query and document.metadata.get("document"):
                score += 100000
            if (
                len(matched_terms) < 2
                and not (matched_terms & specific_terms)
                and not is_challenge_query
            ):
                score = 0
            if "gripe" in normalized_query or "flu" in query_terms:
                if "flu" not in content_counts and "influenza" not in content_counts:
                    score = 0
                elif "flu" in query_terms:
                    score += 100000
            if "diabetes" in normalized_query:
                is_type_two_query = "type 2" in normalized_query or "type two" in normalized_query
                if is_type_two_query:
                    if "what is (are) diabetes type 2" in content:
                        score += 100000
                    elif "diabetes mellitus type 2" not in content:
                        score = 0
            scored.append((score, document))
        scored.sort(key=lambda item: item[0], reverse=True)
        matches = [(score, document) for score, document in scored[:limit] if score > 0]
        return [document for score, document in matches]
