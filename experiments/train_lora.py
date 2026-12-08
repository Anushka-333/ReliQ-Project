"""ReliQ Domain Adaptation: Fine-tunes SmolLM2 on Computer Networks QA using LoRA.

Can be run locally (if GPU available) or executed inside Google Colab.
"""

import argparse
import json
import os
import sys
from pathlib import Path
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune SmolLM2 with LoRA on Computer Networks benchmark")
    parser.add_argument(
        "--base_model",
        type=str,
        default="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        help="Base Hugging Face model identifier",
    )
    parser.add_argument(
        "--train_file",
        type=str,
        default="data/benchmarks/train.jsonl",
        help="Path to training jsonl split",
    )
    parser.add_argument(
        "--val_file",
        type=str,
        default="data/benchmarks/val.jsonl",
        help="Path to validation jsonl split",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models/adapters/smollm2_cn_lora",
        help="Output directory to save trained LoRA adapter",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Per-device batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate")
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA attention dimension rank")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA scaling alpha")
    return parser.parse_args()


class QADataset(torch.utils.data.Dataset):
    """Dataset class formatting QA pairs with ChatML template for Causal LM training."""

    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        self.examples = []
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset split not found at {path}")

        system_msg = (
            "You are ReliQ, an authoritative and factual AI assistant specializing in "
            "Computer Networks. Answer technical networking questions accurately, "
            "concisely, and according to official protocol specifications."
        )

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                messages = [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": item["question"]},
                    {"role": "assistant", "content": item["reference_answer"]},
                ]
                formatted = tokenizer.apply_chat_template(messages, tokenize=False)
                tokenized = tokenizer(
                    formatted,
                    max_length=max_length,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt",
                )
                input_ids = tokenized["input_ids"].squeeze(0)
                attention_mask = tokenized["attention_mask"].squeeze(0)
                labels = input_ids.clone()
                # Mask out pad tokens from loss calculation
                labels[labels == tokenizer.pad_token_id] = -100

                self.examples.append({
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def main():
    args = parse_args()
    print("=== ReliQ Domain Adaptation: LoRA Fine-Tuning ===")
    print(f"Base Model: {args.base_model}")
    print(f"Train File: {args.train_file}")
    print(f"Output Directory: {args.output_dir}")
    print(f"LoRA Configuration: rank={args.lora_r}, alpha={args.lora_alpha}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Execution Device: {device.upper()}")
    if device == "cpu":
        print("Note: Running on CPU. For fast training (<15 mins), run on Google Colab T4 GPU.")

    # 1. Load Tokenizer
    print("\n[1/5] Loading Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Load Datasets
    print("\n[2/5] Preparing Training & Validation Datasets...")
    train_dataset = QADataset(args.train_file, tokenizer)
    val_dataset = QADataset(args.val_file, tokenizer)
    print(f"Loaded {len(train_dataset)} training examples, {len(val_dataset)} validation examples.")

    # 3. Load Model
    print("\n[3/5] Loading Base Model...")
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
    )

    # 4. Attach LoRA Configuration
    print("\n[4/5] Applying LoRA Adapter Configuration...")
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        bias="none",
    )
    lora_model = get_peft_model(model, peft_config)
    lora_model.print_trainable_parameters()

    # 5. Training
    print("\n[5/5] Starting Fine-Tuning...")
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=2,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    trainer = Trainer(
        model=lora_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
    )

    trainer.train()

    # Save final LoRA adapter weights and tokenizer
    print(f"\nSaving fine-tuned LoRA adapter to {args.output_dir}...")
    lora_model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # Save metadata
    adapter_meta = {
        "base_model": args.base_model,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
        "train_examples": len(train_dataset),
        "val_examples": len(val_dataset),
        "epochs": args.epochs,
    }
    with open(Path(args.output_dir) / "reliq_adapter_metadata.json", "w", encoding="utf-8") as f_meta:
        json.dump(adapter_meta, f_meta, indent=2)

    print("=== Training Complete! LoRA Adapter is ready for local deployment. ===")


if __name__ == "__main__":
    main()
