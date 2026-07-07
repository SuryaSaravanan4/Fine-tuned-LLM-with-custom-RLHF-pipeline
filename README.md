# Fine-Tuned LLM with Custom RLHF Pipeline
![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)
Fine-tuning **Llama 3.2-3B** on Anthropic's human preference dataset using a full RLHF pipeline — Supervised Fine-Tuning (SFT) with QLoRA, running on dual T4 GPUs via Kaggle.
The goal: take a raw base model and align it to produce responses humans actually prefer, using the same core technique behind ChatGPT and Claude.
---
## What is RLHF?

Reinforcement Learning from Human Feedback (RLHF) is the alignment technique that turns a raw language model into a helpful assistant. It has three stages:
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
This repo implements **all three RLHF stages plus evaluation** with a production-grade training setup — 4-bit quantization, LoRA adapters, and gradient checkpointing to fit a 3B parameter model on commodity GPUs.
---
## Repo Structure
├── notebooks/
│   └── fine-tuned-llm-rlhf.ipynb   # Stage 1: SFT training notebook
├── src/
│   ├── reward_model.py              # Stage 2: Reward model implementation
│   ├── ppo_alignment.py             # Stage 3: PPO alignment implementation
│   └── evaluate.py                  # Stage 4: Base vs. aligned model evaluation
├── configs/
│   └── training_config.yaml         # Hyperparameters and training config
├── .env.example                     # Environment variable template
├── requirements.txt                 # Dependencies
└── README.md
---
## Setup
### Prerequisites
- Python 3.11+
- Kaggle account with GPU enabled (T4 x2 recommended)
- HuggingFace account with Llama 3.2 access approved
- Weights & Biases account (free)
### Installation
```bash
git clone https://github.com/SuryaSaravanan4/Fine-tuned-LLM-with-custom-RLHF-pipeline.git
cd Fine-tuned-LLM-with-custom-RLHF-pipeline
pip install -r requirements.txt
```
### Environment Variables
```bash
cp .env.example .env
```
Fill in your `.env` with real values:
HUGGINGFACE_TOKEN=your_token_here
WANDB_API_KEY=your_key_here
WANDB_PROJECT=fine-tuned-llm-rlhf
### Running the Training
1. Open `notebooks/fine-tuned-llm-rlhf.ipynb` on Kaggle with GPU accelerator
2. Add two Kaggle secrets: `HF_TOKEN` (HuggingFace) and `WANDB_API_KEY` (Weights & Biases)
3. Accept the Llama 3.2 license on [HuggingFace](https://huggingface.co/meta-llama/Llama-3.2-3B)
4. Run all cells — this produces the SFT model at `sft_model/` and logs training curves to W&B
5. Train the reward model: `python src/reward_model.py --base_model meta-llama/Llama-3.2-3B --output_dir ./reward_model`
6. Run PPO alignment: `python src/ppo_alignment.py --sft_model_path ./sft_model --reward_model_path ./reward_model --output_dir ./ppo_model`
7. Evaluate the aligned model against the base model: `python src/evaluate.py --baseline_model meta-llama/Llama-3.2-3B --candidate_model ./ppo_model --reward_model_path ./reward_model`

Steps 5–7 run outside the notebook (locally or in a Kaggle script cell) and read HuggingFace/W&B credentials from `.env` via `python-dotenv`.
---
## Training Details
### What was used
- **Base model:** `meta-llama/Llama-3.2-3B`
- **Dataset:** `Anthropic/hh-rlhf` — 5,000 training examples
- **Hardware:** Dual NVIDIA T4 GPUs (Kaggle)
- **Quantization:** 4-bit NF4 via `bitsandbytes`
- **PEFT:** LoRA adapters on `q_proj` + `v_proj` layers
### Hyperparameters
| Parameter | Value |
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
## Key Techniques
**4-bit NF4 Quantization (QLoRA)**
Instead of loading the full 3B model in float32 (~12GB), quantize weights to 4-bit NormalFloat format (~2GB). Compute still happens in float16 — only storage is compressed.
```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
```
**LoRA (Low-Rank Adaptation)**
Instead of updating all 3 billion parameters, inject small trainable rank-8 matrices into the attention layers. Only ~0.1% of parameters are trained.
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
## Experiment Tracking
Training metrics tracked with [Weights & Biases](https://wandb.ai).
> Training curves and reward scores will be added here after Stage 1 run completes.
---
## Dataset
[Anthropic/hh-rlhf](https://huggingface.co/datasets/Anthropic/hh-rlhf) — pairs of human-AI conversations labeled as `chosen` and `rejected`. Used by Anthropic to train Claude.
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
| `wandb` | Experiment tracking |
| `python-dotenv` | Environment variable management |
---
## Next Steps
- [x] Stage 2: Train reward model on chosen/rejected pairs
- [x] Stage 3: PPO alignment loop using reward model signal
- [x] Stage 4: Evaluate aligned vs base model on held-out preference pairs (`src/evaluate.py`)
- [ ] Actually run all four stages on Kaggle and add wandb training curves + eval win-rate to this README
- [ ] Push fine-tuned LoRA adapters to HuggingFace Hub

All four stages are implemented but not yet executed end-to-end — the code above is ready to run on Kaggle, but no model has actually been trained yet.
---
## License
Base model weights are subject to [Meta's Llama 3.2 license](https://huggingface.co/meta-llama/Llama-3.2-3B). Dataset is under the Anthropic HH-RLHF license. Code in this repo is MIT.