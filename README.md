# Fine-Tuned LLM with Custom RLHF Pipeline

Fine-tuning **Llama 3.2-3B** on Anthropic's human preference dataset using a full RLHF pipeline — Supervised Fine-Tuning (SFT) with QLoRA, running on dual T4 GPUs via Kaggle.

The goal: take a raw base model and align it to produce responses humans actually prefer, using the same core technique behind ChatGPT and Claude.

---

## What is RLHF?

Reinforcement Learning from Human Feedback (RLHF) is the alignment technique that turns a raw language model into a helpful assistant. It has three stages:

```
Base LLM
   │
   ▼
┌──────────────────────────────────┐
│  Stage 1: Supervised Fine-Tuning │  ← Train on "chosen" responses from
│          (SFT)                   │    human preference data
└──────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────┐
│  Stage 2: Reward Model Training  │  ← Learn to score responses the way
│                                  │    humans would score them
└──────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────┐
│  Stage 3: PPO / Alignment        │  ← Optimize the SFT model using the
│                                  │    reward model as the signal
└──────────────────────────────────┘
   │
   ▼
Aligned LLM
```

This repo implements **Stage 1 (SFT)** with a production-grade training setup — 4-bit quantization, LoRA adapters, and gradient checkpointing to fit a 3B parameter model on commodity GPUs.

---

## Setup

### What was used
- **Base model:** `meta-llama/Llama-3.2-3B`
- **Dataset:** `Anthropic/hh-rlhf` — 5,000 training examples from Anthropic's Human Helpfulness and Harmlessness dataset
- **Hardware:** Dual NVIDIA T4 GPUs (Kaggle)
- **Quantization:** 4-bit NF4 via `bitsandbytes` — reduces VRAM from ~6GB to ~2GB
- **PEFT:** LoRA adapters on `q_proj` + `v_proj` layers (rank=8, alpha=16)

### Training config
| Hyperparameter | Value |
|---|---|
| Epochs | 1 |
| Batch size | 2 |
| Gradient accumulation steps | 8 (effective batch = 16) |
| Learning rate | 2e-4 |
| Max sequence length | 256 |
| Optimizer | `paged_adamw_8bit` |
| Precision | fp16 |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Target modules | q_proj, v_proj |

---

## Key techniques

**4-bit NF4 Quantization (QLoRA)**
Instead of loading the full 3B model in float32 (~12GB), quantize weights to 4-bit NormalFloat format (~2GB). Compute still happens in float16 — only storage is compressed. This is what makes running a 3B model on a single T4 possible.

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
```

**LoRA (Low-Rank Adaptation)**
Instead of updating all 3 billion parameters, inject small trainable rank-8 matrices into the attention layers. Only ~0.1% of parameters are trained — everything else is frozen. Fast, cheap, and the adapters can be merged back into the base model or swapped at inference time.

```python
lora_config = LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    task_type="CAUSAL_LM",
)
```

**Gradient Checkpointing**
Trades compute for memory — recomputes activations during the backward pass instead of storing them. Essential for fitting long sequences in limited VRAM.

---

## Dataset

[Anthropic/hh-rlhf](https://huggingface.co/datasets/Anthropic/hh-rlhf) — pairs of human-AI conversations labeled as `chosen` (preferred response) and `rejected` (dispreferred response). Used by Anthropic to train Claude.

For SFT, only the `chosen` responses are used as training targets — teaching the model to produce the kind of responses humans prefer before reward modeling begins.

---

## Repo structure

```
├── fine-tuned-llm-with-custom-rlhf-pipeline.ipynb   # Full training notebook
└── README.md
```

---

## How to run

1. Open the notebook on [Kaggle](https://www.kaggle.com) with a GPU accelerator (T4 x2 recommended)
2. Add your HuggingFace token as a Kaggle secret named `HF_TOKEN`
3. Accept the Llama 3.2 license on [HuggingFace](https://huggingface.co/meta-llama/Llama-3.2-3B)
4. Run all cells

---

## Stack

| Library | Role |
|---|---|
| `transformers` | Model loading, tokenizer, generation |
| `trl` | SFTTrainer, training loop |
| `peft` | LoRA adapter config and injection |
| `bitsandbytes` | 4-bit NF4 quantization |
| `datasets` | HH-RLHF dataset loading |
| `accelerate` | Multi-GPU device mapping |

---

## Next steps

- [ ] Stage 2: Train a reward model on chosen/rejected pairs
- [ ] Stage 3: PPO alignment loop using the reward model signal
- [ ] Evaluate aligned vs. base model on held-out preference pairs
- [ ] Push fine-tuned LoRA adapters to HuggingFace Hub

---

## License

Base model weights are subject to [Meta's Llama 3.2 license](https://huggingface.co/meta-llama/Llama-3.2-3B). Dataset is under the Anthropic HH-RLHF license. Code in this repo is MIT.
