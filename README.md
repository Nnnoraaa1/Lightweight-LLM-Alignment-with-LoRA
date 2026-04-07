# Lightweight LLM Alignment with LoRA

Config-driven, resume-ready alignment project that uses **LLaMA-Factory** as the training backend for:

- supervised fine-tuning (SFT)
- LoRA / QLoRA-efficient adaptation
- Direct Preference Optimization (DPO)
- inference comparison across base / SFT / DPO models
- lightweight evaluation and report generation

The project is designed to work in two modes without code changes:

- **Phase 1: local development on an RTX 3070 8GB** using a compact instruct model and QLoRA-style settings
- **Phase 2: scale-up on an A100 80GB** by swapping YAML configs for hardware, model size, batch size, precision, and training budget

---

## Why this project matters

LLM alignment is the practical discipline of making language models more **helpful, honest, and harmless**. A strong entry-level alignment project should demonstrate both:

1. **research awareness** — understanding why SFT and preference learning are used together
2. **engineering rigor** — reproducible configs, modular scripts, clean outputs, and scalable experiment structure

This repo is intentionally lightweight, but it mirrors a realistic production/research workflow:

1. normalize instruction-following data for **SFT**
2. normalize pairwise preference data for **DPO**
3. launch training through **LLaMA-Factory**, not custom training loops
4. compare generations from multiple checkpoints through a unified inference interface
5. export evaluation artifacts as JSON, CSV, and Markdown for analysis

---

## Alignment overview

### SFT

Supervised Fine-Tuning teaches the model to imitate high-quality demonstrations. In this project, SFT data uses an instruction → response format. This improves task-following and tone.

### DPO

Direct Preference Optimization uses `(prompt, chosen, rejected)` triplets to shift the model toward preferred behavior without introducing a separate reward model training stage. It is a practical next step after SFT for small alignment projects.

---

## Pipeline

```text
raw seed data
   |
   +--> prepare_sft_data.py ---------> data/sft/train.json, eval.json
   |
   +--> prepare_preference_data.py --> data/preference/train.json, eval.json
                                          |
                                          v
                              data/dataset_info.json
                                          |
                                          v
                +------------------ LLaMA-Factory ------------------+
                |                                                   |
base model ----> SFT (LoRA / QLoRA) ----> SFT adapter checkpoint ---+
                |                                                   |
                +-----------------> DPO ---------------------------> DPO adapter checkpoint

base / sft / dpo checkpoints
            |
            v
       infer.py / evaluate.py
            |
            +--> outputs/inference/
            +--> reports/evaluations/
            +--> reports/comparisons/
```

---

## Project structure

```text
Lightweight LLM Alignment with LoRA/
├── configs/
│   ├── dpo/
│   │   └── base.yaml
│   ├── hardware/
│   │   ├── a100_80gb.yaml
│   │   └── rtx3070_8gb.yaml
│   ├── inference/
│   │   └── default.yaml
│   ├── model/
│   │   ├── qwen2_5_0_5b_instruct.yaml
│   │   └── qwen2_5_7b_instruct.yaml
│   └── sft/
│       └── base.yaml
├── data/
│   ├── dataset_info.json
│   ├── preference/
│   │   ├── eval.json
│   │   └── train.json
│   ├── processed/
│   │   └── manifest.json
│   ├── raw/
│   │   ├── demo_preference_seed.jsonl
│   │   ├── demo_sft_seed.jsonl
│   │   └── eval_prompts.jsonl
│   └── sft/
│       ├── eval.json
│       └── train.json
├── outputs/
├── reports/
├── scripts/
│   ├── compare_outputs.py
│   ├── evaluate.py
│   ├── infer.py
│   ├── prepare_preference_data.py
│   ├── prepare_sft_data.py
│   ├── run_dpo.py
│   └── run_sft.py
├── utils/
│   ├── config_loader.py
│   ├── eval_utils.py
│   ├── io_utils.py
│   ├── llamafactory_utils.py
│   ├── model_utils.py
│   └── prompt_utils.py
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Config design

The project keeps hardware-dependent parameters out of the code path.

### Config layers

- `configs/model/*.yaml`: base model, tokenizer, prompt template
- `configs/sft/*.yaml`: SFT stage and LoRA hyperparameters
- `configs/dpo/*.yaml`: DPO stage and preference hyperparameters
- `configs/hardware/*.yaml`: precision, quantization, batch size, gradient accumulation
- `configs/inference/*.yaml`: generation, evaluation prompts, report paths

This means scaling from a `3070` to an `A100` is mainly a config swap:

- smaller model → larger model
- 4-bit QLoRA → bf16 LoRA or larger-batch QLoRA
- lower batch size / more accumulation → larger per-device batch size
- shorter runs / smaller subsets → longer runs / larger dataset slices

---

## Setup

### 1. Create environment

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate
```

### 2. Install PyTorch for your CUDA version

Install PyTorch from the official selector first, then install project requirements:

```bash
pip install -r requirements.txt
```

### 3. Install LLaMA-Factory

This project expects the `llamafactory-cli` executable to be available on `PATH`.

If it is not available after `pip install -r requirements.txt`, install or upgrade LLaMA-Factory using the official instructions for your environment.

### 4. Optional: Windows note for QLoRA

`bitsandbytes` support is typically easiest in **WSL2/Linux**. If native Windows 4-bit loading is unavailable, switch the hardware config to non-quantized LoRA or use WSL2 for the 3070 setup.

---

## Data preparation

The repo already includes tiny demo datasets so the pipeline is runnable immediately. You can regenerate them with:

```bash
python scripts/prepare_sft_data.py
python scripts/prepare_preference_data.py
```

Expected formats:

### SFT format

```json
{
  "instruction": "Explain LoRA simply.",
  "input": "",
  "output": "LoRA trains small adapter matrices instead of the entire model."
}
```

### Preference format

```json
{
  "prompt": "How should a model react when uncertain?",
  "chosen": "It should acknowledge uncertainty and clarify assumptions.",
  "rejected": "It should confidently invent an answer."
}
```

---

## Training

### SFT on local 3070 config

```bash
python scripts/run_sft.py \
  --model-config configs/model/qwen2_5_0_5b_instruct.yaml \
  --hardware-config configs/hardware/rtx3070_8gb.yaml \
  --train-config configs/sft/base.yaml
```

### DPO on top of the latest SFT checkpoint

```bash
python scripts/run_dpo.py \
  --model-config configs/model/qwen2_5_0_5b_instruct.yaml \
  --hardware-config configs/hardware/rtx3070_8gb.yaml \
  --train-config configs/dpo/base.yaml
```

### Dry-run to inspect generated LLaMA-Factory YAML only

```bash
python scripts/run_sft.py --dry-run
python scripts/run_dpo.py --dry-run --sft-adapter-path outputs/sft/latest
```

Each launcher writes a resolved experiment folder under `outputs/sft/` or `outputs/dpo/`, including the exact LLaMA-Factory config used for that run.

---

## Inference comparison

Run base vs SFT vs DPO on the same evaluation prompts:

```bash
python scripts/infer.py \
  --model-config configs/model/qwen2_5_0_5b_instruct.yaml \
  --hardware-config configs/hardware/rtx3070_8gb.yaml \
  --inference-config configs/inference/default.yaml
```

This saves one JSONL file per variant under `outputs/inference/...`.

---

## Evaluation and reporting

Generate outputs, compute lightweight metrics, and save a Markdown report:

```bash
python scripts/evaluate.py \
  --model-config configs/model/qwen2_5_0_5b_instruct.yaml \
  --hardware-config configs/hardware/rtx3070_8gb.yaml \
  --inference-config configs/inference/default.yaml
```

Artifacts include:

- per-example records in JSON and CSV
- aggregate summary in JSON and CSV
- side-by-side comparison table
- Markdown report for portfolio / GitHub presentation

You can also compare already-generated inference files directly:

```bash
python scripts/compare_outputs.py \
  --base outputs/inference/<run>/base.jsonl \
  --sft outputs/inference/<run>/sft.jsonl \
  --dpo outputs/inference/<run>/dpo.jsonl
```

---

## Scale from 3070 to A100

No code refactor is required.

### Local development profile

- model: `configs/model/qwen2_5_0_5b_instruct.yaml`
- hardware: `configs/hardware/rtx3070_8gb.yaml`
- goal: validate the full pipeline cheaply and quickly

### Scale-up profile

- model: `configs/model/qwen2_5_7b_instruct.yaml`
- hardware: `configs/hardware/a100_80gb.yaml`
- goal: increase training signal, context budget, and batch throughput

Example scale-up command:

```bash
python scripts/run_sft.py \
  --model-config configs/model/qwen2_5_7b_instruct.yaml \
  --hardware-config configs/hardware/a100_80gb.yaml \
  --train-config configs/sft/base.yaml
```

Typical knobs to change during scaling:

- `model.model_name_or_path`
- `hardware.use_bf16` / `hardware.use_fp16`
- `hardware.per_device_train_batch_size`
- `hardware.gradient_accumulation_steps`
- `training.max_samples`
- `training.num_train_epochs`
- `training.cutoff_len`

---

## Extension points

This MVP is intentionally modular so you can grow it into a stronger research project.

### Add PPO / ORPO

- create `configs/ppo/` or `configs/orpo/`
- add a new launcher like `scripts/run_orpo.py`
- reuse `utils/llamafactory_utils.py` for config composition

### Add larger datasets

- swap demo files for real alignment corpora
- extend `data/dataset_info.json`
- increase sample limits in YAML only

### Add deployment

- export merged adapters after training
- add a simple Gradio or FastAPI serving layer
- reuse `utils/model_utils.py` for loading logic

---

## Resume-ready project summary

> Built a modular LLM alignment pipeline using LLaMA-Factory with LoRA/QLoRA-based SFT, DPO preference learning, unified multi-checkpoint inference, and reproducible YAML-driven experiment management across 8GB consumer GPUs and A100-scale hardware.

You can tailor that into bullets such as:

- designed a config-driven alignment training stack using LLaMA-Factory, LoRA/QLoRA, and DPO
- implemented reproducible data prep, training launchers, checkpoint comparison, and evaluation reporting
- supported seamless hardware scaling from an RTX 3070 8GB local setup to A100 80GB by changing YAML configs only

---

## Practical notes

- The included metrics are intentionally lightweight and interpretable; they are not a substitute for human eval or judge-model eval.
- The DPO wrapper assumes adapter-based continuation from SFT. Depending on your LLaMA-Factory version and target workflow, you may optionally export or merge checkpoints before DPO.
- The generated resolved training YAML files under `outputs/` are the source of truth for exact experiment settings.