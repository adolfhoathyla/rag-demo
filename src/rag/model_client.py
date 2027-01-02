import os
from pathlib import Path

SYSTEM_PROMPT = (
    "Answer in English, concisely, and only using the provided context. "
    "Do not diagnose or prescribe directly. If evidence is insufficient, say so. "
    "Every answer requires human validation."
)


class LocalLanguageModel:
    generation_mode = "local_model"

    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None
        self.adapter_loaded = False
        self.adapter_path = Path(os.getenv("FINE_TUNED_MODEL_DIR", "outputs/qlora-adapter"))
        self.base_model = os.getenv("MODEL_NAME", "HuggingFaceTB/SmolLM2-135M-Instruct")

    def available(self) -> bool:
        return self.adapter_path.exists() or bool(os.getenv("BASE_MODEL_NAME"))

    def _load(self) -> bool:
        if self._model is not None:
            return True

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            model_name = os.getenv("BASE_MODEL_NAME", self.base_model)
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token

            self._model = AutoModelForCausalLM.from_pretrained(model_name)
            if self.adapter_path.exists():
                from peft import PeftModel
                self._model = PeftModel.from_pretrained(self._model, str(self.adapter_path))
                self.adapter_loaded = True

            if torch.backends.mps.is_available():
                self._model = self._model.to("mps")
            self._model.eval()
            return True
        except Exception:
            self._model = None
            self._tokenizer = None
            self.adapter_loaded = False
            return False

    def generate(self, question: str, context: str, max_new_tokens: int = 256) -> str:
        if not self._load():
            raise RuntimeError("Modelo local indisponível. Execute o fine-tuning ou configure BASE_MODEL_NAME.")

        import torch

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context[:3000]}\n\nQuestion: {question}",
            },
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer(prompt, return_tensors="pt")
        if torch.backends.mps.is_available():
            inputs = inputs.to("mps")

        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                pad_token_id=self._tokenizer.eos_token_id,
                repetition_penalty=1.15,
                no_repeat_ngram_size=3,
            )
        return self._tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class GeminiLanguageModel:
    generation_mode = "remote_model"

    def __init__(self) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

    def generate(self, question: str, context: str, max_new_tokens: int = 256) -> str:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY não está configurada no ambiente.")
        if not self.model:
            raise RuntimeError("GEMINI_MODEL não está configurado no ambiente.")

        import httpx

        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": (
                                f"Context:\n{context[:6000]}\n\nQuestion: {question}"
                            )
                        }
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": max_new_tokens,
            },
        }
        try:
            response = httpx.post(
                url,
                headers={"x-goog-api-key": self.api_key},
                json=payload,
                timeout=90.0,
            )
            response.raise_for_status()
            candidates = response.json().get("candidates", [])
            parts = candidates[0]["content"]["parts"]
            content = "\n".join(
                part["text"] for part in parts if part.get("text") and not part.get("thought")
            )
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Falha ao consultar o Gemini (HTTP {exc.response.status_code})."
            ) from exc
        except (
            httpx.HTTPError,
            AttributeError,
            KeyError,
            IndexError,
            TypeError,
            ValueError,
        ) as exc:
            raise RuntimeError(
                f"Falha ao consultar o Gemini ({type(exc).__name__})."
            ) from exc

        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("O Gemini retornou uma resposta vazia ou bloqueada.")
        return content.strip()
