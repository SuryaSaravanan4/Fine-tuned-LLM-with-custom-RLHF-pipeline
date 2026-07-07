"""
Stage 4: Evaluation

Compares two policies — typically the base/SFT model vs. the PPO-aligned model —
by generating completions for held-out HH-RLHF prompts and scoring them with the
trained reward model. Reports each model's mean reward and the win-rate of
"candidate" over "baseline".

Usage:
    python evaluate.py --baseline_model meta-llama/Llama-3.2-3B \
                        --candidate_model ./ppo_model \
                        --reward_model_path ./reward_model \
                        --num_eval_prompts 200

This script is Stage 4 of the RLHF pipeline:
    Stage 1 (SFT)          → fine-tuned-llm-rlhf.ipynb
    Stage 2 (Reward Model) → reward_model.py
    Stage 3 (PPO)          → ppo_alignment.py
    Stage 4 (Evaluation)   → evaluate.py               ← this file
"""

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import load_dataset
from dotenv import load_dotenv
from huggingface_hub import login
from peft import AutoPeftModelForCausalLM, AutoPeftModelForSequenceClassification
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

load_dotenv()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class EvalConfig:
    """All settings for comparing two policies via the reward model."""

    baseline_model: str = "meta-llama/Llama-3.2-3B"
    candidate_model: str = "./ppo_model"
    reward_model_path: str = "./reward_model"
    tokenizer_path: str = "./sft_model"

    dataset_name: str = "Anthropic/hh-rlhf"
    eval_split: str = "test[:200]"
    num_eval_prompts: int = 200
    max_prompt_length: int = 256
    max_new_tokens: int = 128
    eval_batch_size: int = 4
    seed: int = 42

    output_file: str = "./eval_results.jsonl"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def extract_prompt(chosen_text: str) -> str:
    """Same convention used in ppo_alignment.py: keep everything up to and
    including the final "Assistant:" turn marker."""
    marker = "\n\nAssistant:"
    idx = chosen_text.rfind(marker)
    if idx == -1:
        return chosen_text
    return chosen_text[: idx + len(marker)]


def load_eval_prompts(cfg: EvalConfig) -> list:
    dataset = load_dataset(cfg.dataset_name, split=cfg.eval_split)
    prompts = [extract_prompt(ex["chosen"]) for ex in dataset]
    return prompts[: cfg.num_eval_prompts]


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_policy(model_path: str, bnb_config: BitsAndBytesConfig):
    """
    Load a causal LM for generation. Works for both a plain HF model id (the
    raw base model, no adapter) and a LoRA checkpoint directory produced by
    the SFT notebook or ppo_alignment.py (detected via adapter_config.json).
    """
    if (Path(model_path) / "adapter_config.json").exists():
        return AutoPeftModelForCausalLM.from_pretrained(
            model_path, is_trainable=False, quantization_config=bnb_config, device_map="auto"
        )
    return AutoModelForCausalLM.from_pretrained(
        model_path, quantization_config=bnb_config, device_map="auto"
    )


def load_reward_model(reward_model_path: str, bnb_config: BitsAndBytesConfig):
    return AutoPeftModelForSequenceClassification.from_pretrained(
        reward_model_path,
        num_labels=1,
        is_trainable=False,
        quantization_config=bnb_config,
        device_map="auto",
    )


# ---------------------------------------------------------------------------
# Generation + scoring
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_completions(model, tokenizer, prompts: list, cfg: EvalConfig) -> list:
    completions = []
    for i in range(0, len(prompts), cfg.eval_batch_size):
        batch = prompts[i : i + cfg.eval_batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cfg.max_prompt_length,
        ).to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=cfg.max_new_tokens,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.pad_token_id,
        )
        for prompt, output_ids, input_ids in zip(batch, outputs, inputs["input_ids"]):
            response_ids = output_ids[input_ids.shape[0] :]
            response = tokenizer.decode(response_ids, skip_special_tokens=True)
            completions.append(prompt + response)
    return completions


@torch.no_grad()
def score_completions(reward_model, tokenizer, texts: list, cfg: EvalConfig) -> list:
    scores = []
    for i in range(0, len(texts), cfg.eval_batch_size):
        batch = texts[i : i + cfg.eval_batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cfg.max_prompt_length + cfg.max_new_tokens,
        ).to(reward_model.device)
        logits = reward_model(**inputs).logits.squeeze(-1)
        scores.extend(logits.float().cpu().tolist())
    return scores


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def evaluate(cfg: EvalConfig):
    hf_token = os.environ.get("HUGGINGFACE_TOKEN")
    if hf_token:
        login(token=hf_token)

    torch.manual_seed(cfg.seed)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts = load_eval_prompts(cfg)
    print(f"Evaluating on {len(prompts)} held-out prompts")

    print(f"Loading baseline model from {cfg.baseline_model}...")
    baseline = load_policy(cfg.baseline_model, bnb_config)
    baseline_completions = generate_completions(baseline, tokenizer, prompts, cfg)
    del baseline
    torch.cuda.empty_cache()

    print(f"Loading candidate model from {cfg.candidate_model}...")
    candidate = load_policy(cfg.candidate_model, bnb_config)
    candidate_completions = generate_completions(candidate, tokenizer, prompts, cfg)
    del candidate
    torch.cuda.empty_cache()

    print(f"Loading reward model from {cfg.reward_model_path}...")
    reward_model = load_reward_model(cfg.reward_model_path, bnb_config)
    reward_tokenizer = AutoTokenizer.from_pretrained(cfg.reward_model_path)
    if reward_tokenizer.pad_token is None:
        reward_tokenizer.pad_token = reward_tokenizer.eos_token

    baseline_scores = score_completions(reward_model, reward_tokenizer, baseline_completions, cfg)
    candidate_scores = score_completions(reward_model, reward_tokenizer, candidate_completions, cfg)

    wins = sum(c > b for c, b in zip(candidate_scores, baseline_scores))
    win_rate = wins / len(prompts)
    mean_baseline = sum(baseline_scores) / len(baseline_scores)
    mean_candidate = sum(candidate_scores) / len(candidate_scores)

    print("\n--- Results ---")
    print(f"Baseline  ({cfg.baseline_model}): mean reward = {mean_baseline:.4f}")
    print(f"Candidate ({cfg.candidate_model}): mean reward = {mean_candidate:.4f}")
    print(f"Candidate win-rate over baseline: {win_rate:.1%} ({wins}/{len(prompts)})")

    with open(cfg.output_file, "w", encoding="utf-8") as f:
        for prompt, b_comp, c_comp, b_score, c_score in zip(
            prompts, baseline_completions, candidate_completions, baseline_scores, candidate_scores
        ):
            f.write(
                json.dumps(
                    {
                        "prompt": prompt,
                        "baseline_completion": b_comp,
                        "candidate_completion": c_comp,
                        "baseline_reward": b_score,
                        "candidate_reward": c_score,
                        "candidate_wins": c_score > b_score,
                    }
                )
                + "\n"
            )
    print(f"Per-example results saved to {cfg.output_file} ✓")


def parse_args() -> EvalConfig:
    parser = argparse.ArgumentParser(description="Evaluate RLHF policies against the reward model")
    cfg = EvalConfig()

    parser.add_argument("--baseline_model", default=cfg.baseline_model)
    parser.add_argument("--candidate_model", default=cfg.candidate_model)
    parser.add_argument("--reward_model_path", default=cfg.reward_model_path)
    parser.add_argument("--tokenizer_path", default=cfg.tokenizer_path)
    parser.add_argument("--dataset_name", default=cfg.dataset_name)
    parser.add_argument("--eval_split", default=cfg.eval_split)
    parser.add_argument("--num_eval_prompts", type=int, default=cfg.num_eval_prompts)
    parser.add_argument("--max_new_tokens", type=int, default=cfg.max_new_tokens)
    parser.add_argument("--eval_batch_size", type=int, default=cfg.eval_batch_size)
    parser.add_argument("--output_file", default=cfg.output_file)

    args = parser.parse_args()
    for k, v in vars(args).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)

    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    evaluate(cfg)
