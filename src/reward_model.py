"""
Stage 2: Reward Model Training

Trains a reward model on Anthropic's HH-RLHF dataset using chosen/rejected pairs.
The reward model learns to score responses the way humans would — it assigns higher
scores to "chosen" responses and lower scores to "rejected" responses.

Usage:
    python reward_model.py --base_model meta-llama/Llama-3.2-3B \
                           --output_dir ./reward_model \
                           --num_train_epochs 1 \
                           --per_device_train_batch_size 2

This script is Stage 2 of the RLHF pipeline:
    Stage 1 (SFT)          → fine-tuned-llm-rlhf.ipynb
    Stage 2 (Reward Model) → reward_model.py          ← this file
    Stage 3 (PPO)          → ppo_alignment.py         (coming)
"""

import argparse
import gc
import os
from dataclasses import dataclass, field
from typing import Optional

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import RewardConfig, RewardTrainer


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class RewardModelConfig:
    """All hyperparameters for reward model training in one place."""

    # Model
    base_model: str = "meta-llama/Llama-3.2-3B"
    output_dir: str = "./reward_model"

    # Data
    dataset_name: str = "Anthropic/hh-rlhf"
    train_split: str = "train[:5000]"
    eval_split: str = "test[:500]"
    max_length: int = 512

    # LoRA
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: list = field(default_factory=lambda: ["q_proj", "v_proj"])

    # Training
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 50
    save_steps: int = 200
    fp16: bool = True
    gradient_checkpointing: bool = True


# ---------------------------------------------------------------------------
# Data preprocessing
# ---------------------------------------------------------------------------

def preprocess_reward_data(tokenizer, max_length: int):
    """
    Returns a preprocessing function for the HH-RLHF chosen/rejected format.

    The reward model is trained with a pairwise ranking loss:
        loss = -log(sigmoid(r_chosen - r_rejected))

    where r_chosen and r_rejected are the scalar reward scores output by the model.
    TRL's RewardTrainer expects the tokenized chosen and rejected sequences as
    input_ids_chosen, attention_mask_chosen, input_ids_rejected, attention_mask_rejected.
    """

    def preprocess(example):
        chosen_enc = tokenizer(
            example["chosen"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        rejected_enc = tokenizer(
            example["rejected"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        return {
            "input_ids_chosen": chosen_enc["input_ids"],
            "attention_mask_chosen": chosen_enc["attention_mask"],
            "input_ids_rejected": rejected_enc["input_ids"],
            "attention_mask_rejected": rejected_enc["attention_mask"],
        }

    return preprocess


def load_and_prepare_dataset(tokenizer, cfg: RewardModelConfig):
    """Load HH-RLHF and return tokenized train/eval splits."""
    train_dataset = load_dataset(cfg.dataset_name, split=cfg.train_split)
    eval_dataset = load_dataset(cfg.dataset_name, split=cfg.eval_split)

    preprocess = preprocess_reward_data(tokenizer, cfg.max_length)

    train_dataset = train_dataset.map(
        preprocess, batched=False, remove_columns=train_dataset.column_names
    )
    eval_dataset = eval_dataset.map(
        preprocess, batched=False, remove_columns=eval_dataset.column_names
    )

    print(f"Train examples: {len(train_dataset)}, Eval examples: {len(eval_dataset)}")
    return train_dataset, eval_dataset


# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

def build_reward_model(cfg: RewardModelConfig):
    """
    Load a causal LM as a sequence classifier with num_labels=1.

    The final linear layer projects the last-token hidden state to a single
    scalar, which is the reward score. LoRA adapters are injected to keep
    the trainable parameter count small (~0.1% of total).
    """
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    tokenizer.pad_token = tokenizer.eos_token
    # For reward models, pad on the right so the last real token is the one scored
    tokenizer.padding_side = "right"

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.base_model,
        num_labels=1,                      # single scalar reward output
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.pad_token_id = tokenizer.eos_token_id

    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=cfg.gradient_checkpointing
    )

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type=TaskType.SEQ_CLS,
        target_modules=cfg.lora_target_modules,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(cfg: RewardModelConfig):
    """Full reward model training loop."""
    os.makedirs(cfg.output_dir, exist_ok=True)

    # Free any stale GPU memory before loading the model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Building reward model from {cfg.base_model}...")
    model, tokenizer = build_reward_model(cfg)

    print("Loading and preprocessing dataset...")
    train_dataset, eval_dataset = load_and_prepare_dataset(tokenizer, cfg)

    reward_config = RewardConfig(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler_type,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        fp16=cfg.fp16,
        gradient_checkpointing=cfg.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        report_to="none",
        max_length=cfg.max_length,
        remove_unused_columns=False,
    )

    trainer = RewardTrainer(
        model=model,
        args=reward_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    print("Starting reward model training...")
    trainer.train()
    print("Reward model training complete ✓")

    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"Reward model saved to {cfg.output_dir} ✓")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> RewardModelConfig:
    parser = argparse.ArgumentParser(description="Train a reward model for RLHF Stage 2")
    cfg = RewardModelConfig()

    parser.add_argument("--base_model", default=cfg.base_model)
    parser.add_argument("--output_dir", default=cfg.output_dir)
    parser.add_argument("--dataset_name", default=cfg.dataset_name)
    parser.add_argument("--train_split", default=cfg.train_split)
    parser.add_argument("--eval_split", default=cfg.eval_split)
    parser.add_argument("--max_length", type=int, default=cfg.max_length)
    parser.add_argument("--num_train_epochs", type=int, default=cfg.num_train_epochs)
    parser.add_argument("--per_device_train_batch_size", type=int, default=cfg.per_device_train_batch_size)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=cfg.gradient_accumulation_steps)
    parser.add_argument("--learning_rate", type=float, default=cfg.learning_rate)
    parser.add_argument("--lora_r", type=int, default=cfg.lora_r)
    parser.add_argument("--lora_alpha", type=int, default=cfg.lora_alpha)

    args = parser.parse_args()
    for k, v in vars(args).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)

    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)
