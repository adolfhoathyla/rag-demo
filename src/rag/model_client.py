import os
from pathlib import Path


class LocalLanguageModel:
    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None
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

            if torch.backends.mps.is_available():
                self._model = self._model.to("mps")
            self._model.eval()
            return True
        except Exception:
            self._model = None
            self._tokenizer = None
            return False

    def generate(self, question: str, context: str, max_new_tokens: int = 256) -> str:
        if not self._load():
            raise RuntimeError("Modelo local indisponível. Execute o fine-tuning ou configure BASE_MODEL_NAME.")

        import torch

        prompt = (
            "<s>[INST] Responda apenas com base no contexto abaixo. "
            "Não diagnostique nem prescreva diretamente. Declare quando faltar evidência.\n"
            f"Contexto:\n{context[:3000]}\n\nPergunta: {question} [/INST]"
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
