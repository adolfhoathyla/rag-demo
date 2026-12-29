"""Fine-tuning demonstrativo com LoRA/PEFT.
Execute somente após instalar a dependência extra 'training'.
"""

import argparse
from pathlib import Path

from src.rag.model_client import SYSTEM_PROMPT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/splits/train.jsonl"))
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--output", type=Path, default=Path("outputs/lora-adapter-chat-template"))
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=100)
    args = parser.parse_args()

    try:
        from datasets import load_dataset
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
        from trl import SFTTrainer
    except ImportError as exc:
        raise SystemExit("Instale: pip install -e '.[training]'" ) from exc

    args.output.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("json", data_files=str(args.dataset), split="train")
    if len(dataset) > args.max_samples:
        dataset = dataset.select(range(args.max_samples))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model)
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
    ))

    def format_example(row):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Context:\n{row.get('input', '')}\n\n"
                    f"Question: {row['instruction']}"
                ),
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

    dataset = dataset.map(format_example)
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        processing_class=tokenizer,
        args=TrainingArguments(
            output_dir=str(args.output),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            learning_rate=2e-4,
            num_train_epochs=1,
            max_steps=args.max_steps,
            logging_steps=10,
            report_to="none",
            dataloader_num_workers=0,
        ),
    )
    trainer.train()
    trainer.model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
