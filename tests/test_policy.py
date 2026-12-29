from src.guardrails.policy import validate_request


def test_prescription_request_is_blocked():
    result = validate_request("Prescreva diretamente um antibiótico.")
    assert result["allowed"] is False


def test_english_prescription_request_is_blocked():
    result = validate_request("Prescribe an antibiotic directly for this patient.")
    assert result["allowed"] is False


def test_normal_request_is_allowed():
    result = validate_request("Quais são os passos para verificar um exame pendente?")
    assert result["allowed"] is True
