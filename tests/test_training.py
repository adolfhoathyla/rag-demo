from types import SimpleNamespace

from src.training.train import format_example


class SyntheticTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False
        assert add_generation_prompt is False
        return "\n".join(message["role"] + ": " + message["content"] for message in messages)


def test_format_example_contains_context_question_and_answer():
    row = {
        "instruction": "What should I do?",
        "input": "A synthetic medical context.",
        "output": "Human validation is required.",
    }

    formatted = format_example(row, SyntheticTokenizer())

    assert "system:" in formatted["text"]
    assert "Context:\nA synthetic medical context." in formatted["text"]
    assert "Question: What should I do?" in formatted["text"]
    assert "assistant: Human validation is required." in formatted["text"]
