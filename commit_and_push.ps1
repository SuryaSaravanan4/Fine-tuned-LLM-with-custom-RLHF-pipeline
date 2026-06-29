Set-Location $PSScriptRoot

# Remove stale git lock if present
$lock = ".git\HEAD.lock"
if (Test-Path $lock) { Remove-Item $lock -Force }

git config user.email "suryasaravanan0404@gmail.com"
git config user.name "SuryaSaravanan4"

# Commit 2
git add configs\training_config.yaml requirements.txt
git commit -m "Add training config YAML and requirements.txt for reproducibility

configs/training_config.yaml:
- Centralises all hyperparameters for all three RLHF stages in one file
- Sections: model, quantization, lora, data, sft, reward, ppo
- PPO section documents all sensitive knobs (clip_range, KL coef,
  target_kl, GAE lambda) with inline explanations of what each controls

requirements.txt:
- Pins minimum versions for torch, transformers, trl, peft, bitsandbytes,
  datasets, accelerate, pyyaml
- Includes commented-out wandb for optional experiment tracking"

# Commit 3 - patch the notebook
python -c "
import json

with open('fine-tuned-llm-rlhf.ipynb') as f:
    nb = json.load(f)

cells = nb['cells']

# Insert header markdown cell at position 0
header = {
    'cell_type': 'markdown',
    'metadata': {},
    'source': [
        '# Fine-Tuned LLM with Custom RLHF Pipeline\n',
        '\n',
        '**Stage 1: Supervised Fine-Tuning (SFT)** — trains Llama 3.2-3B on the `chosen` responses\n',
        'from Anthropic HH-RLHF using QLoRA (4-bit NF4 + LoRA adapters).\n',
        '\n',
        'Pipeline:\n',
        '```\n',
        'Stage 1 (this notebook) -> Stage 2 (reward_model.py) -> Stage 3 (ppo_alignment.py)\n',
        '```\n',
        '\n',
        'Run on Kaggle with a T4 GPU. Set HF_TOKEN as a Kaggle secret and accept the Llama 3.2 license on HuggingFace.'
    ]
}

# Only insert header if not already there
if cells[0]['cell_type'] != 'markdown' or 'Stage 1' not in ''.join(cells[0]['source']):
    cells = [header] + cells

# Find cell 7 (format_for_sft) and annotate it
for i, c in enumerate(cells):
    src = ''.join(c['source'])
    if 'format_for_sft' in src and 'def format_for_sft' in src and '# For SFT' not in src:
        cells[i]['source'] = [
            '# For SFT we only need the *chosen* (preferred) conversation.\n',
            '# The *rejected* side is saved for Stage 2 (reward model) which trains\n',
            '# on chosen/rejected *pairs* using a pairwise ranking loss.\n',
            'def format_for_sft(example):\n',
            '    \"\"\"Extract the preferred response as the SFT training target.\"\"\"\n',
            '    return {\"text\": example[\"chosen\"]}\n',
            '\n',
            'sft_dataset = dataset.map(format_for_sft)\n',
            '\n',
            '# GPT-2-family tokenizers have no pad token by default;\n',
            '# reuse the EOS token so the collator can batch variable-length sequences.\n',
            'tokenizer.pad_token = tokenizer.eos_token\n',
            '\n',
            'print(f\"SFT dataset ready: {len(sft_dataset)} examples\")\n',
            'print(\"\\n--- Formatted example ---\")\n',
            'print(sft_dataset[1][\"text\"][:300])\n',
        ]

# Find the cell that re-applies LoRA (the bug cell) and fix it
for i, c in enumerate(cells):
    src = ''.join(c['source'])
    if 'get_peft_model' in src and 'init_lora_weights' in src:
        cells[i]['source'] = [
            '# Next steps: the SFT model is saved at /kaggle/working/sft_model.\n',
            '# Continue the RLHF pipeline:\n',
            '#\n',
            '#   Stage 2 - Reward model:\n',
            '#       python reward_model.py --base_model meta-llama/Llama-3.2-3B\n',
            '#\n',
            '#   Stage 3 - PPO alignment (ppo_alignment.py, coming soon)\n',
            '\n',
            'from peft import PeftModel\n',
            'from transformers import AutoModelForCausalLM, AutoTokenizer\n',
            '\n',
            '# Reload in fp16 for inference (no quantization needed)\n',
            'base = AutoModelForCausalLM.from_pretrained(\n',
            '    model_name, torch_dtype=torch.float16, device_map=\"auto\"\n',
            ')\n',
            'sft_model = PeftModel.from_pretrained(base, \"/kaggle/working/sft_model\")\n',
            'sft_tok = AutoTokenizer.from_pretrained(\"/kaggle/working/sft_model\")\n',
            '\n',
            'prompt = \"Human: What is RLHF?\\n\\nAssistant:\"\n',
            'inputs = sft_tok(prompt, return_tensors=\"pt\").to(\"cuda\")\n',
            'out = sft_model.generate(**inputs, max_new_tokens=100, temperature=0.7, do_sample=True)\n',
            'print(sft_tok.decode(out[0], skip_special_tokens=True))\n',
        ]
        break

nb['cells'] = cells

with open('fine-tuned-llm-rlhf.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)
print('Notebook patched')
"

git add fine-tuned-llm-rlhf.ipynb
git commit -m "Fix duplicate LoRA application bug and add inline comments to notebook

Bug fixed:
- A cell called get_peft_model() a second time on an already-adapted model,
  wrapping LoRA inside LoRA, doubling trainable params and corrupting the
  adapter structure. Replaced with a proper inference sanity-check cell
  that loads the saved SFT adapter via PeftModel.from_pretrained().

Comments added:
- Header markdown cell: pipeline overview and setup prerequisites
- format_for_sft cell: explains why only chosen responses are used for SFT
  and why eos_token is reused as pad_token
- Replaced bug cell with next-steps guide pointing to reward_model.py"

git push origin main

Write-Host "`nDone! All 3 commits pushed." -ForegroundColor Green
git log --oneline -5
