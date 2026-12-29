from pathlib import Path

import httpx
import pytest

from src.rag.assistant import RAGAssistant
from src.rag.model_client import GeminiLanguageModel


def test_gemini_model_requires_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    client = GeminiLanguageModel()

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        client.generate("Synthetic question?", "Synthetic context.")


def test_gemini_model_calls_generate_content(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-key")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    captured = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Synthetic answer."},
                                {"text": "Raciocínio oculto", "thought": True},
                            ]
                        }
                    }
                ]
            }

    def fake_post(url, *, headers, json, timeout):
        captured.update(url=url, headers=headers, payload=json, timeout=timeout)
        return Response()

    monkeypatch.setattr(httpx, "post", fake_post)
    answer = GeminiLanguageModel().generate("Synthetic question?", "Synthetic context.")

    assert answer == "Synthetic answer."
    assert captured["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "test-model:generateContent"
    )
    assert captured["headers"]["x-goog-api-key"] == "test-only-key"
    assert captured["payload"]["contents"][0]["parts"][0]["text"].endswith(
        "Question: Synthetic question?"
    )
    assert captured["payload"]["generationConfig"]["maxOutputTokens"] == 256


def test_assistant_selects_gemini_provider(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "gemini")
    assistant = RAGAssistant(Path("data/synthetic_medical.jsonl"))

    assert isinstance(assistant.language_model, GeminiLanguageModel)
