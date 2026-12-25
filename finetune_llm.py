"""Production-style LoRA fine-tuning of a small open LLM with HF PEFT + TRL.

This is the real pipeline the NumPy demo mirrors. It does NOT run in the
offline demo: it requires a GPU (recommended) and extra packages:

    pip install torch transformers peft trl datasets accelerate

Default base model: Qwen/Qwen2.5-0.5B-Instruct (small, open weights).
Alternative: TinyLlama/TinyLlama-1.1B-Chat-v1.0.

Usage (on a GPU machine / Colab):
    python finetune_llm.py --data data/instructions.jsonl --epochs 3
    python finetune_llm.py --help

Input data: JSONL, one {"instruction": ..., "response": ...} per line.
Output: LoRA adapter weights saved to ./lora-adapter (a few MB), which can
be loaded on top of the frozen base model or merged into it.
"""
import argparse
import json
import os


def parse_args():
    p = argparse.ArgumentParser(description="LoRA fine-tune a small LLM (PEFT/TRL)")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--data", default="data/instructions.jsonl")
    p.add_argument("--output-dir", default="lora-adapter")
    # LoRA hyperparameters
    p.add_argument("--r", type=int, default=16, help="LoRA rank")
    p.add_argument("--alpha", type=float, default=32.0, help="LoRA alpha (scaling = alpha/r)")
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument(
        "--target-modules",
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj"],
        help="Attention projections to adapt (add gate/up/down_proj for MLP)",
    )
    # Training hyperparameters
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-length", type=int, default=512)
    return p.parse_args()


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def format_example(row):
    """Simple instruction format; swap for the model's chat template if needed."""
    return f"### Instruction:\n{row['instruction']}\n\n### Response:\n{row['response']}"


def main():
    args = parse_args()
    # Heavy imports live here so `python -m py_compile` / --help stay light
    # and the offline demo never needs torch installed.
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    rows = load_jsonl(args.data)
    dataset = Dataset.from_list([{"text": format_example(r)} for r in rows])
    print(f"Loaded {len(rows)} instruction examples from {args.data}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=args.r,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules=args.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()  # typically <1% of total parameters

    training_args = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="epoch",
        max_length=args.max_length,
        report_to=[],
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()

    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)      # adapter only, a few MB
    tokenizer.save_pretrained(args.output_dir)
    print(f"LoRA adapter saved to {args.output_dir}/")
    print("Merge for deployment: PeftModel.from_pretrained(base, dir).merge_and_unload()")


if __name__ == "__main__":
    main()
