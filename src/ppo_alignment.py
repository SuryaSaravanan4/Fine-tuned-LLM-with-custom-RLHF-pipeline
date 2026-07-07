"""
Stage 3: PPO Alignment

Optimizes the SFT policy against the trained reward model using Proximal Policy
Optimization. This is the final stage of the RLHF pipeline: the policy generates
responses to HH-RLHF prompts, the reward model scores them, and PPO updates the
policy to maximize expected reward while a KL penalty keeps it close to the SFT
model (via the frozen reference policy).

Usage:
    python ppo_alignment.py --sft_model_path ./sft_model \
                             --reward_model_path ./reward_model \
                             --output_dir ./ppo_model \
                             --total_episodes 10000

This script is Stage 3 of the RLHF pipeline:
    Stage 1 (SFT)          → fine-tuned-llm-rlhf.ipynb
    Stage 2 (Reward Model) → reward_model.py
    Stage 3 (PPO)          → ppo_alignment.py         ← this file

Requires TRL's experimental PPO API (trl.experimental.ppo), which expects the
policy/reward/value models as separate AutoModelForCausalLM /
AutoModelForSequenceClassification instances rather than a single combined
model with a value head.
"""

import argparse
import gc
import os
from dataclasses import dataclass, field

import torch
from datasets import load_dataset
from dotenv import load_dotenv
from huggingface_hub import login
from peft import AutoPeftModelForCausalLM, AutoPeftModelForSequenceClassification
from transformers import AutoTokenizer, BitsAndBytesConfig
from trl.experimental.ppo import PPOConfig, PPOTrainer

load_dotenv()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class PPOAlignmentConfig:
    """All hyperparameters for PPO alignment training in one place."""

    # Models — both are LoRA checkpoints produced by earlier stages
    sft_model_path: str = "./sft_model"
    reward_model_path: str = "./reward_model"
    output_dir: str = "./ppo_model"

    # Data
    dataset_name: str = "Anthropic/hh-rlhf"
    train_split: str = "train[:5000]"
    eval_split: str = "test[:500]"
    max_prompt_length: int = 256

    # PPO
    learning_rate: float = 1e-5
    num_ppo_epochs: int = 4
    num_mini_batches: int = 1
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    total_episodes: int = 10000
    response_length: int = 128
    temperature: float = 0.7
    kl_coef: float = 0.2
    cliprange: float = 0.2
    cliprange_value: float = 0.2
    vf_coef: float = 0.1
    gamma: float = 1.0
    lam: float = 0.95
    missing_eos_penalty: float = 1.0
    local_rollout_forward_batch_size: int = 2
    logging_steps: int = 10
    save_steps: int = 200
    dataset_num_proc: int = 4


# ---------------------------------------------------------------------------
# Data preprocessing
# ---------------------------------------------------------------------------

def extract_prompt(chosen_text: str) -> str:
    """
    HH-RLHF "chosen"/"rejected" fields contain the full multi-turn conversation.
    PPO needs just the prompt the policy should respond to — everything up to
    and including the final "Assistant:" turn marker.
    """
    marker = "\n\nAssistant:"
    idx = chosen_text.rfind(marker)
    if idx == -1:
        return chosen_text
    return chosen_text[: idx + len(marker)]


def prepare_dataset(dataset, tokenizer, cfg: PPOAlignmentConfig):
    """Extract prompts from HH-RLHF and pre-tokenize them (no padding; the
    PPOTrainer's collator pads dynamically per batch)."""

    def to_prompt(example):
        return {"prompt": extract_prompt(example["chosen"])}

    dataset = dataset.map(
        to_prompt, remove_columns=dataset.column_names, num_proc=cfg.dataset_num_proc
    )

    def tokenize(example):
        return tokenizer(
            example["prompt"],
            truncation=True,
            max_length=cfg.max_prompt_length,
            padding=False,
        )

    dataset = dataset.map(
        tokenize, batched=True, remove_columns=["prompt"], num_proc=cfg.dataset_num_proc
    )
    return dataset


# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

def build_models(cfg: PPOAlignmentConfig):
    """
    Load the four models PPO needs:
      - policy:      the trainable SFT LoRA adapter, continued into PPO
      - ref_policy:  a frozen copy of the same SFT adapter (KL anchor)
      - reward_model: the frozen trained reward model (scores completions)
      - value_model: a trainable copy of the reward model (estimates value)

    All four are loaded from LoRA checkpoints saved by earlier stages via
    AutoPeftModel*, which reads adapter_config.json to find and load the
    underlying base model automatically.
    """
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.sft_model_path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    policy = AutoPeftModelForCausalLM.from_pretrained(
        cfg.sft_model_path,
        is_trainable=True,
        quantization_config=bnb_config,
        device_map="auto",
    )
    ref_policy = AutoPeftModelForCausalLM.from_pretrained(
        cfg.sft_model_path,
        is_trainable=False,
        quantization_config=bnb_config,
        device_map="auto",
    )
    reward_model = AutoPeftModelForSequenceClassification.from_pretrained(
        cfg.reward_model_path,
        num_labels=1,
        is_trainable=False,
        quantization_config=bnb_config,
        device_map="auto",
    )
    value_model = AutoPeftModelForSequenceClassification.from_pretrained(
        cfg.reward_model_path,
        num_labels=1,
        is_trainable=True,
        quantization_config=bnb_config,
        device_map="auto",
    )

    for m in (policy, ref_policy, reward_model, value_model):
        m.config.pad_token_id = tokenizer.pad_token_id

    return policy, ref_policy, reward_model, value_model, tokenizer


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(cfg: PPOAlignmentConfig):
    """Full PPO alignment training loop."""
    hf_token = os.environ.get("HUGGINGFACE_TOKEN")
    if hf_token:
        login(token=hf_token)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Loading policy from {cfg.sft_model_path} and reward model from {cfg.reward_model_path}...")
    policy, ref_policy, reward_model, value_model, tokenizer = build_models(cfg)

    print("Loading and preparing dataset...")
    train_dataset = load_dataset(cfg.dataset_name, split=cfg.train_split)
    eval_dataset = load_dataset(cfg.dataset_name, split=cfg.eval_split)
    train_dataset = prepare_dataset(train_dataset, tokenizer, cfg)
    eval_dataset = prepare_dataset(eval_dataset, tokenizer, cfg)
    print(f"Train prompts: {len(train_dataset)}, Eval prompts: {len(eval_dataset)}")

    ppo_config = PPOConfig(
        output_dir=cfg.output_dir,
        learning_rate=cfg.learning_rate,
        num_ppo_epochs=cfg.num_ppo_epochs,
        num_mini_batches=cfg.num_mini_batches,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        total_episodes=cfg.total_episodes,
        response_length=cfg.response_length,
        temperature=cfg.temperature,
        kl_coef=cfg.kl_coef,
        cliprange=cfg.cliprange,
        cliprange_value=cfg.cliprange_value,
        vf_coef=cfg.vf_coef,
        gamma=cfg.gamma,
        lam=cfg.lam,
        missing_eos_penalty=cfg.missing_eos_penalty,
        local_rollout_forward_batch_size=cfg.local_rollout_forward_batch_size,
        stop_token="eos",
        sft_model_path=cfg.sft_model_path,
        reward_model_path=cfg.reward_model_path,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        report_to="wandb" if os.environ.get("WANDB_API_KEY") else "none",
    )

    trainer = PPOTrainer(
        args=ppo_config,
        processing_class=tokenizer,
        model=policy,
        ref_model=ref_policy,
        reward_model=reward_model,
        value_model=value_model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    print("Starting PPO alignment training...")
    trainer.train()
    print("PPO training complete ✓")

    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"Aligned policy saved to {cfg.output_dir} ✓")

    print("Sample completions from the aligned policy:")
    trainer.generate_completions()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> PPOAlignmentConfig:
    parser = argparse.ArgumentParser(description="PPO-align an SFT model for RLHF Stage 3")
    cfg = PPOAlignmentConfig()

    parser.add_argument("--sft_model_path", default=cfg.sft_model_path)
    parser.add_argument("--reward_model_path", default=cfg.reward_model_path)
    parser.add_argument("--output_dir", default=cfg.output_dir)
    parser.add_argument("--dataset_name", default=cfg.dataset_name)
    parser.add_argument("--train_split", default=cfg.train_split)
    parser.add_argument("--eval_split", default=cfg.eval_split)
    parser.add_argument("--max_prompt_length", type=int, default=cfg.max_prompt_length)
    parser.add_argument("--learning_rate", type=float, default=cfg.learning_rate)
    parser.add_argument("--num_ppo_epochs", type=int, default=cfg.num_ppo_epochs)
    parser.add_argument(
        "--per_device_train_batch_size", type=int, default=cfg.per_device_train_batch_size
    )
    parser.add_argument(
        "--gradient_accumulation_steps", type=int, default=cfg.gradient_accumulation_steps
    )
    parser.add_argument("--total_episodes", type=int, default=cfg.total_episodes)
    parser.add_argument("--response_length", type=int, default=cfg.response_length)

    args = parser.parse_args()
    for k, v in vars(args).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)

    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)
