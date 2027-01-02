"""Fine-tuning demonstrativo com LoRA ou QLoRA/PEFT.

Execute com o extra "training" instalado. QLoRA requer CUDA e bitsandbytes.
"""

import argparse
import importlib.util
from pathlib import Path

from src.rag.model_client import SYSTEM_PROMPT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Treinar um adapter LoRA ou QLoRA")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/splits/train.jsonl"))
    parser.add_argument("--validation-dataset", type=Path, default=Path("data/processed/splits/validation.jsonl"))
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--output", type=Path, default=Path("outputs/qlora-adapter"))
    parser.add_argument("--method", choices=("lora", "qlora"), default="qlora")
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--max-validation-samples", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def validate_hardware(method: str) -> None:
    if method != "qlora":
        return

    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "QLoRA requer uma GPU NVIDIA com CUDA e bitsandbytes. "
            "Use --method lora em CPU ou Apple Silicon/MPS."
        )
    if importlib.util.find_spec("bitsandbytes") is None:
        raise SystemExit(
            "QLoRA requer o pacote bitsandbytes. Instale com: "
            "pip install -e '.[training]'"
        )


def format_example(row: dict, tokenizer) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n{row.get('input', '')}\n\nQuestion: {row['instruction']}",
        },
        {"role": "assistant", "content": row["output"]},
    ]
    return {
        "text": tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    }


def main() -> None:
    args = parse_args()
    validate_hardware(args.method)

    try:
        from datasets import load_dataset
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            TrainingArguments,
        )
        from trl import SFTTrainer
    except ImportError as exc:
        raise SystemExit("Instale: pip install -e '.[training]'") from exc

    if not args.dataset.exists():
        raise SystemExit(f"Dataset de treino não encontrado: {args.dataset}")
    if not args.validation_dataset.exists():
        raise SystemExit(f"Dataset de validação não encontrado: {args.validation_dataset}")

    args.output.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset("json", data_files=str(args.dataset), split="train")
    validation_dataset = load_dataset(
        "json", data_files=str(args.validation_dataset), split="train"
    )
    if len(dataset) > args.max_samples:
        dataset = dataset.select(range(args.max_samples))
    if len(validation_dataset) > args.max_validation_samples:
        validation_dataset = validation_dataset.select(range(args.max_validation_samples))

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {}
    if args.method == "qlora":
        model_kwargs = {
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype="bfloat16",
            ),
            "device_map": "auto",
        }

    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if args.method == "qlora":
        model = prepare_model_for_kbit_training(model)

    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.rank,
            lora_alpha=args.alpha,
            lora_dropout=0.05,
            target_modules="all-linear",
        ),
    )

    dataset = dataset.map(lambda row: format_example(row, tokenizer))
    validation_dataset = validation_dataset.map(
        lambda row: format_example(row, tokenizer)
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        args=TrainingArguments(
            output_dir=str(args.output),
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=1,
            learning_rate=args.learning_rate,
            num_train_epochs=1,
            max_steps=args.max_steps,
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=10,
            save_strategy="steps",
            save_steps=10,
            save_total_limit=3,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            seed=args.seed,
            report_to="none",
            dataloader_num_workers=0,
        ),
    )
    trainer.train()
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
