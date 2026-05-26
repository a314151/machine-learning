#!/usr/bin/env python3
"""
Compare text generation between base model and LoRA fine-tuned model.
Usage:
    CUDA_VISIBLE_DEVICES=0 python generate_compare.py \
        --model_name Qwen/Qwen2.5-0.5B \
        --adapter_dir checkpoints/task4_lora \
        --output_path outputs/comparison.md
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# Default prompts for classical Chinese ML style evaluation
DEFAULT_PROMPTS = [
    "所谓自注意力机制者，",
    "RoPE 者，",
    "语言模型所以预测下一词者，",
    "梯度下降之法，",
    "多头注意力之妙，",
]

# Generation parameters
GEN_KWARGS = {
    "max_new_tokens": 160,
    "temperature": 0.8,
    "top_p": 0.9,
    "do_sample": True,
    "pad_token_id": None,  # set after tokenizer loaded
}


def parse_args():
    parser = argparse.ArgumentParser(description="Compare base vs fine-tuned model generation")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--adapter_dir", type=str, default="checkpoints/task4_lora")
    parser.add_argument("--output_path", type=str, default="outputs/comparison.md")
    parser.add_argument("--max_new_tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.9)
    return parser.parse_args()


def load_base_model(model_name: str):
    """Load base model and tokenizer."""
    print(f"Loading base model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # for generation

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def load_finetuned_model(base_model, tokenizer, adapter_dir: str):
    """Load LoRA adapter onto a fresh copy of the base model."""
    print(f"Loading LoRA adapter from: {adapter_dir}")
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model = model.merge_and_unload()  # merge for faster inference
    model.eval()
    return model


def generate_text(model, tokenizer, prompt: str, gen_kwargs: dict) -> str:
    """Generate text for a single prompt."""
    # Qwen/Qwen2.5-0.5B is a base causal LM, so plain continuation prompts
    # match the next-token fine-tuning objective better than chat templates.
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            **gen_kwargs,
        )
    # Decode only the newly generated tokens
    generated = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    return generated.strip()


def main():
    args = parse_args()
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "do_sample": True,
    }

    # Load models
    base_model, tokenizer = load_base_model(args.model_name)
    gen_kwargs["pad_token_id"] = tokenizer.pad_token_id

    # Load a separate base model reference for fine-tuned (merge adapter into base)
    base_model_fresh, _ = load_base_model(args.model_name)
    finetuned_model = load_finetuned_model(base_model_fresh, tokenizer, args.adapter_dir)

    # Generate comparisons
    lines = [
        "# Base Model vs Fine-tuned Model — Generation Comparison",
        "",
        f"**Model:** {args.model_name}",
        f"**Adapter:** {args.adapter_dir}",
        "",
        "| # | Prompt | Base Model Output | Fine-tuned Model Output |",
        "|---|--------|------------------|------------------------|",
    ]

    for i, prompt in enumerate(DEFAULT_PROMPTS, 1):
        print(f"\n[{i}/{len(DEFAULT_PROMPTS)}] Prompt: {prompt}")
        print("  Generating with base model...")
        base_out = generate_text(base_model, tokenizer, prompt, gen_kwargs)
        print("  Generating with fine-tuned model...")
        ft_out = generate_text(finetuned_model, tokenizer, prompt, gen_kwargs)

        # Escape pipes for Markdown table
        base_md = base_out.replace("\n", "<br>").replace("|", "\\|")
        ft_md = ft_out.replace("\n", "<br>").replace("|", "\\|")
        prompt_md = prompt.replace("|", "\\|")

        lines.append(f"| {i} | {prompt_md} | {base_md} | {ft_md} |")

    # Write output
    content = "\n".join(lines) + "\n"
    output_path.write_text(content, encoding="utf-8")
    print(f"\nComparison saved to {output_path}")


if __name__ == "__main__":
    main()
