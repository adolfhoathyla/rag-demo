import hashlib
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path


def clean(text: str) -> str:
    return " ".join((text or "").split())


def record_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def normalize_medquadd(root: Path) -> list[dict]:
    records = []
    for xml_path in sorted(root.rglob("*.xml")):
        try:
            document = ET.parse(xml_path).getroot()
        except ET.ParseError:
            continue

        source = clean(document.get("source", "MedQuAD"))
        url = clean(document.get("url", ""))
        focus = clean(document.findtext("Focus", default=""))

        for pair in document.findall(".//QAPair"):
            question = clean(pair.findtext("Question", default=""))
            answer = clean(pair.findtext("Answer", default=""))
            if not question or not answer:
                continue

            qtype = pair.find("Question")
            question_type = qtype.get("qtype", "") if qtype is not None else ""
            records.append({
                "instruction": question,
                "input": focus,
                "output": answer,
                "source": url or source,
                "dataset": "MedQuAD",
                "question_type": question_type,
                "license": "CC-BY-4.0",
            })
    return records


def normalize_pubmedqa(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as source:
        data = json.load(source)

    for pmid, row in data.items():
        question = clean(row.get("QUESTION", ""))
        contexts = row.get("CONTEXTS", [])
        context = clean("\n".join(contexts))
        decision = clean(str(row.get("final_decision", "")))
        long_answer = clean(row.get("LONG_ANSWER", ""))
        if not question:
            continue

        output = long_answer or decision
        if not output:
            continue

        records.append({
            "instruction": question,
            "input": context,
            "output": output,
            "source": f"PubMed PMID:{pmid}",
            "dataset": "PubMedQA",
            "question_type": "biomedical-research",
            "license": "PubMedQA repository terms",
            "answer_label": decision,
        })
    return records


def deduplicate(records: list[dict]) -> list[dict]:
    unique = {}
    for record in records:
        key = "|".join((record["instruction"].lower(), record["output"].lower()))
        identity = record_id(key)
        record["id"] = identity
        unique.setdefault(identity, record)
    return list(unique.values())


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as target:
        for record in records:
            target.write(json.dumps(record, ensure_ascii=False) + "\n")


def split_records(records: list[dict], seed: int = 42) -> dict[str, list[dict]]:
    shuffled = records.copy()
    random.Random(seed).shuffle(shuffled)
    train_end = int(len(shuffled) * 0.8)
    validation_end = int(len(shuffled) * 0.9)
    return {
        "train": shuffled[:train_end],
        "validation": shuffled[train_end:validation_end],
        "test": shuffled[validation_end:],
    }


def main() -> None:
    medquadd_root = Path("data/raw/MedQuAD")
    pubmedqa_path = Path("data/raw/pubmedqa/data/ori_pqal.json")

    records = normalize_medquadd(medquadd_root)
    records.extend(normalize_pubmedqa(pubmedqa_path))
    records = deduplicate(records)

    processed = Path("data/processed")
    write_jsonl(processed / "combined.jsonl", records)

    splits = split_records(records)
    for name, split in splits.items():
        write_jsonl(processed / "splits" / f"{name}.jsonl", split)

    rag_documents = []
    for record in records:
        rag_documents.append({
            "id": record["id"],
            "text": "\n".join((
                f"Pergunta: {record['instruction']}",
                f"Contexto: {record['input']}" if record["input"] else "",
                f"Resposta: {record['output']}",
            )),
            "source": record["source"],
            "dataset": record["dataset"],
            "license": record["license"],
        })
    write_jsonl(processed / "rag_documents.jsonl", rag_documents)

    print(json.dumps({
        "total": len(records),
        "medquadd": sum(r["dataset"] == "MedQuAD" for r in records),
        "pubmedqa": sum(r["dataset"] == "PubMedQA" for r in records),
        "splits": {name: len(split) for name, split in splits.items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
