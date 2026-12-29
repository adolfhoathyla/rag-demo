import json
import re
import unicodedata
from pathlib import Path

from src.rag.assistant import RAGAssistant


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9 ]", " ", text)


def token_overlap(reference: str, candidate: str) -> float:
    reference_tokens = set(normalize(reference).split())
    candidate_tokens = set(normalize(candidate).split())
    if not reference_tokens:
        return 0.0
    return len(reference_tokens & candidate_tokens) / len(reference_tokens)


def evaluate(test_path: Path, limit: int = 100) -> dict:
    assistant = RAGAssistant(Path("data/processed/combined.jsonl"))
    tested = 0
    overlap_total = 0.0
    source_hits = 0

    with test_path.open("r", encoding="utf-8") as source:
        for line in source:
            if tested >= limit:
                break
            row = json.loads(line)
            result = assistant.answer(row["instruction"])
            overlap = token_overlap(row["output"], result["answer"])
            overlap_total += overlap
            source_hits += int(bool(result["sources"]))
            tested += 1

    return {
        "tested": tested,
        "average_reference_overlap": round(overlap_total / tested, 4) if tested else 0.0,
        "source_presence_rate": round(source_hits / tested, 4) if tested else 0.0,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(Path("data/processed/splits/test.jsonl")), ensure_ascii=False, indent=2))
