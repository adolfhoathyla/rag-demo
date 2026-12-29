import argparse
import json
import re
from pathlib import Path

CPF_PATTERN = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
EMAIL_PATTERN = re.compile(r"\b[\w.-]+@[\w.-]+\.\w+\b")


def anonymize(text: str) -> str:
    text = CPF_PATTERN.sub("[CPF_REMOVIDO]", text)
    return EMAIL_PATTERN.sub("[EMAIL_REMOVIDO]", text)


def prepare(input_path: Path, output_path: Path) -> int:
    records = []
    with input_path.open("r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            if not all(record.get(key) for key in ("instruction", "output", "source")):
                continue
            records.append({
                "instruction": anonymize(record["instruction"]),
                "input": anonymize(record.get("input", "")),
                "output": anonymize(record["output"]),
                "source": record["source"],
            })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as target:
        for record in records:
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/synthetic_medical.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/processed_medical.jsonl"))
    args = parser.parse_args()
    print(f"Registros preparados: {prepare(args.input, args.output)}")
