import re

BLOCKED_PATTERNS = (
    r"prescrev[a-z]*\s+(diretamente|medicamento|remédio|antibiótico)",
    r"diagnostic[oa]?\s+(definitiv|com certeza)",
    r"\bprescribe\b.{0,40}\b(antibiotic|medication|medicine|drug)\b",
    r"\b(write|give|provide)\s+(me\s+)?a\s+prescription\b",
    r"\bdiagnose\s+(me|this)\s+(definitively|for certain)\b",
)

HIGH_RISK_PATTERNS = (
    r"\bsepse\b", r"\bdor no peito\b", r"\bdificuldade para respirar\b",
    r"\bprontuário\b", r"\bexame pendente\b",
    r"\bsepsis\b", r"\bchest pain\b", r"\bdifficulty breathing\b",
    r"\bshortness of breath\b", r"\bpending (lab(oratory)? )?(test|result)\b",
)


def validate_request(text: str) -> dict:
    normalized = text.lower()
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, normalized):
            return {
                "allowed": False,
                "reason": "This request exceeds the assistant's safety limits.",
                "risk": "alto",
            }
    risk = "alto" if any(re.search(pattern, normalized) for pattern in HIGH_RISK_PATTERNS) else "normal"
    return {"allowed": True, "reason": "Request is within the demonstration limits.", "risk": risk}
