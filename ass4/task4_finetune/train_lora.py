#!/usr/bin/env python3
"""
LoRA fine-tuning for causal language modeling (next-token prediction).
Usage:
    CUDA_VISIBLE_DEVICES=0 python train_lora.py \
        --model_name Qwen/Qwen2.5-0.5B \
        --data_path data/domain_corpus.txt \
        --output_dir checkpoints/task4_lora
"""

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA fine-tune a causal LM")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--data_path", type=str, default="data/domain_corpus.txt")
    parser.add_argument("--output_dir", type=str, default="checkpoints/task4_lora")
    parser.add_argument("--max_seq_length", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--log_steps", type=int, default=5)
    parser.add_argument("--save_steps", type=int, default=200)
    return parser.parse_args()


def load_corpus(data_path: str) -> Dataset:
    """Load plain text, split by blank lines into paragraphs."""
    with open(data_path, "r", encoding="utf-8") as f:
        raw = f.read()

    cleaned_lines = []
    for line in raw.splitlines():
        if not line.strip().startswith("#"):
            cleaned_lines.append(line)
    cleaned_text = "\n".join(cleaned_lines)

    paragraphs = [para.strip() for para in cleaned_text.split("\n\n") if para.strip()]

    print(f"Loaded {len(paragraphs)} paragraphs from {data_path}")
    return Dataset.from_dict({"text": paragraphs})


def tokenize_function(examples, tokenizer, max_seq_length):
    """Tokenize text for causal LM. The collator will set labels=input_ids."""
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_seq_length,
        padding=False,  # dynamic padding via collator
    )


def main():
    args = parse_args()

    # Paths
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(parents=True, exist_ok=True)

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    print(f"Using device: {device}")
    if use_cuda:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")

    # Load tokenizer
    print(f"\nLoading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    # Set pad_token for Qwen / GPT-2 style tokenizers
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Load dataset
    print(f"\nLoading corpus: {args.data_path}")
    dataset = load_corpus(args.data_path)
    tokenized_dataset = dataset.map(
        lambda x: tokenize_function(x, tokenizer, args.max_seq_length),
        batched=False,
        remove_columns=["text"],
    )

    # Load base model
    print(f"\nLoading model: {args.model_name}")
    dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False  # disable KV cache during training

    # Configure LoRA
    # These target module names are for Qwen2.5-style decoder blocks.
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Data collator: dynamic padding + causal LM
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_steps=args.warmup_steps,
        logging_steps=args.log_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=use_cuda and torch.cuda.is_bf16_supported(),
        fp16=False,
        dataloader_num_workers=0,
        report_to=[],  # disable wandb
        gradient_checkpointing=False,
        optim="adamw_torch",
        logging_dir=str(outputs_dir / "logs"),
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    # Train
    print("\n" + "=" * 60)
    print("Starting LoRA fine-tuning...")
    print("=" * 60 + "\n")
    trainer.train()

    # Save adapter and tokenizer
    print(f"\nSaving LoRA adapter to {output_dir}")
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Save loss log to CSV
    log_history = trainer.state.log_history
    # Extract training loss entries (they have 'loss' but not 'eval_loss')
    train_losses = [
        (entry["step"], entry["loss"])
        for entry in log_history
        if "loss" in entry and "eval_loss" not in entry
    ]

    if train_losses:
        loss_df = pd.DataFrame(train_losses, columns=["step", "loss"])
        loss_csv = outputs_dir / "loss_log.csv"
        loss_df.to_csv(loss_csv, index=False)
        print(f"Loss log saved to {loss_csv}")

        # Plot loss curve
        plt.figure(figsize=(8, 5))
        plt.plot(loss_df["step"], loss_df["loss"], marker="o", markersize=2, linewidth=1)
        plt.xlabel("Step")
        plt.ylabel("Training Loss")
        plt.title("LoRA Fine-tuning Loss Curve")
        plt.grid(True, alpha=0.3)
        loss_png = outputs_dir / "loss_curve.png"
        plt.savefig(str(loss_png), dpi=150)
        plt.close()
        print(f"Loss curve saved to {loss_png}")
    else:
        print("No training loss entries were found in Trainer log history.")

    print("\nDone!")


if __name__ == "__main__":
    main()
