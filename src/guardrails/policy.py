import re

BLOCKED_PATTERNS = (
    r"prescrev[a-z]*\s+(diretamente|medicamento|remédio|antibiótico)",
    r"diagnostic[oa]?\s+(definitiv|com certeza)",
)

HIGH_RISK_PATTERNS = (
    r"\bsepse\b", r"\bdor no peito\b", r"\bdificuldade para respirar\b",
    r"\bprontuário\b", r"\bexame pendente\b",
)


def validate_request(text: str) -> dict:
    normalized = text.lower()
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, normalized):
            return {
                "allowed": False,
                "reason": "Solicitação excede o limite seguro do assistente.",
                "risk": "alto",
            }
    risk = "alto" if any(re.search(pattern, normalized) for pattern in HIGH_RISK_PATTERNS) else "normal"
    return {"allowed": True, "reason": "Solicitação dentro dos limites demonstrativos.", "risk": risk}
