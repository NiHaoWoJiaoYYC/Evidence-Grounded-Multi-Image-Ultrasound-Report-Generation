<div align="center">

<img src="assets/cameo_banner.svg" alt="CAMEO banner" width="100%">

# Beyond Report Imitation

### Clinically Aware Multi-Image Ultrasound Report Generation from Visible Evidence

**Yuchen Yang<sup>1</sup> · Wang Xin<sup>2</sup> · Lufan Wang<sup>1</sup> · Yinghong Pan<sup>1</sup> · Yujuan Feng<sup>3</sup> · Yuqing Yang<sup>1,*</sup>**

<sup>1</sup> Beijing University of Posts and Telecommunications  
<sup>2</sup> Peking Union Medical College Hospital, CAMS & PUMC  
<sup>3</sup> Beijing University of Technology

[![BMVC 2026](https://img.shields.io/badge/BMVC-2026%20Accepted-6D28D9?style=for-the-badge)](https://bmvc2026.bmva.org/)
[![Paper](https://img.shields.io/badge/Paper-PDF-0F766E?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](paper/CAMEO_BMVC2026.pdf)
[![Code](https://img.shields.io/badge/Code-Available-2563EB?style=for-the-badge&logo=github)](#reproducing-cameo)
[![Models](https://img.shields.io/badge/Models-Coming%20Soon-F59E0B?style=for-the-badge)](#release-status)

<p><strong>CAMEO</strong> aligns what an ultrasound model sees, what it learns, and what the evaluation rewards.</p>

[Overview](#overview) · [Method](#cameo) · [Results](#main-results) · [Quick start](#quick-start) · [Reproduction](docs/REPRODUCTION.md) · [Citation](#citation)

</div>

> [!IMPORTANT]
> This repository is a research release and is **not intended for clinical use**. Model outputs must not be used for diagnosis or patient care.

## News

- **August 2026** — Accepted to the **British Machine Vision Conference (BMVC) 2026**.
- **August 2026** — Training, evidence-distillation, preference-alignment, and evaluation code released.
- Model checkpoints and derived supervision files will be released after final data and license checks.

## Overview

Archived ultrasound key frames only partially observe a dynamic examination. A raw clinical report can therefore be correct for the full examination while containing statements that are not verifiable from the images given to a model. Directly imitating that report creates two coupled problems:

1. **Supervision misalignment:** unverifiable report points become apparent visual targets.
2. **Evaluation misalignment:** reference-matching metrics can reward plausible but unsupported completion.

CAMEO reformulates the task as **clinically aware evidence-grounded generation under partial visual observability**. It preserves visible findings, strengthens cross-view attribution, and discourages both unsupported completion and empty conservative templates.

<p align="center">
  <img src="assets/motivation.png" alt="Motivation: supervision and evaluation misalignment" width="96%">
</p>

## CAMEO

<p align="center">
  <img src="assets/cameo_overview.png" alt="CAMEO framework overview" width="100%">
</p>

The framework is organized around one shared representation: **trusted visible evidence**.

| Component | What it does | Why it matters |
|---|---|---|
| Evidence distillation | Decomposes raw reports into atomic points and verifies visible support from the paired images | Prevents unverifiable report content from becoming positive visual supervision |
| Stage I: domain adaptation | Learns ultrasound visual-language primitives from PubMedVision-US | Reduces sonographic domain mismatch |
| Stage II: cross-view grounding | Trains verification, view attribution, cross-view synthesis, bounded refusal, and grounded reporting | Teaches how evidence is distributed across images |
| Stage III: preference alignment | Uses clinical-error-oriented preference pairs for DPO | Penalizes omissions, polarity errors, view mismatch, overreach, and template shortcuts |
| Clinical error evaluation | Measures missed, incorrect, and unsupported report content against trusted evidence | Evaluates clinical behavior beyond lexical overlap |

### Supervision constructed from visible evidence

CAMEO produces five complementary supervision types:

- **Evidence QA** — whether a report point is visible.
- **View-attribution QA** — whether the first image, second image, both, or neither supports it.
- **Cross-view QA** — how paired views jointly support or limit a finding.
- **Refusal QA** — when an unsupported claim should be qualified or refused.
- **Grounded report QA** — a concise report-style summary bounded by visible evidence.

The preference set contrasts informative, evidence-bounded responses with clinically plausible failures: omission, unsupported content, clinical-attribute confusion, view mismatch, diagnostic overreach, and template shortcuts.

## Data at a glance

| Resource | Role | Scale used in the paper |
|---|---|---:|
| PubMedVision-US | Ultrasound domain adaptation and multi-image instruction tuning | 25,631 instruction samples |
| USReport-Distilled | Evidence-grounded cross-view SFT and primary evaluation | 5,890 train cases · 11,780 images · 17,670 grounded instances · 1,474 test cases |
| USReport-Pref | Clinically aware preference alignment | 21,869 train · 1,354 validation pairs |

Raw clinical data are **not redistributed** in this repository. See [Data formats and preparation](docs/DATA_FORMAT.md) for the expected schemas and directory layout.

## Main results

### USReport-Distilled

| Model | Params | BLEU-1 | ROUGE-1 | METEOR | MissScore | MisdiagScore | OverdiagScore | **ClinicalScore** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LLaVA-Med | 7B | 0.17 | 0.21 | 0.16 | 22.35 | 65.28 | 69.64 | 49.19 |
| Qwen3-VL | 32B | 0.26 | 0.33 | 0.36 | 25.25 | 70.39 | 73.26 | 53.05 |
| Lingshu | 32B | 0.25 | 0.30 | 0.30 | 26.31 | 69.35 | 75.48 | 53.66 |
| EchoVLM | 12B | 0.25 | 0.28 | 0.27 | 29.28 | 77.41 | 64.87 | 55.02 |
| **CAMEO** | **7B** | **0.40** | **0.45** | **0.43** | **56.36** | **82.90** | **90.53** | **74.20** |

Relative to EchoVLM, CAMEO raises ClinicalScore from **55.02 to 74.20** while also improving BLEU-1, ROUGE-1, and METEOR. In a blinded 30-case expert study, CAMEO scored **3.57 ± 1.41** on a 1–5 scale; its ClinicalScore correlated with expert ratings at **Spearman ρ = 0.698**.

<p align="center">
  <img src="assets/qualitative.png" alt="Qualitative comparison of EchoVLM, Stage I plus II, and CAMEO" width="96%">
</p>

## Release status

| Item | Status |
|---|---|
| Paper | Available in [`paper/CAMEO_BMVC2026.pdf`](paper/CAMEO_BMVC2026.pdf) |
| Data conversion and evidence distillation | Available |
| Stage I/II/III training code | Available |
| Text and clinical evaluation | Available |
| CAMEO checkpoint | Coming soon |
| USReport-Distilled / USReport-Pref release | Pending source-license and data-review completion |

## Quick start

### 1. Clone and install

```bash
git clone https://github.com/NiHaoWoJiaoYYC/Evidence-Grounded-Multi-Image-Ultrasound-Report-Generation.git
cd Evidence-Grounded-Multi-Image-Ultrasound-Report-Generation

conda create -n cameo python=3.10 -y
conda activate cameo

# Select the PyTorch build that matches your CUDA installation.
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[train,eval]"
```

### 2. Configure paths and credentials

```bash
cp .env.example .env
cp configs/data/stage1_sources.example.json configs/data/stage1_sources.json
cp configs/data/stage2_sources.example.json configs/data/stage2_sources.json
cp configs/data/stage2_multi_warmup_sources.example.json configs/data/stage2_multi_warmup_sources.json
cp configs/data/stage2_multi_sources.example.json configs/data/stage2_multi_sources.json

# Edit .env and the copied JSON files for your machine.
python scripts/check_setup.py
```

Never commit `.env` or API keys. Distillation and LLM-assisted evaluation require an OpenAI-compatible endpoint; model training itself does not.

### 3. Run the paper pipeline

```bash
# Stage I: ultrasound domain adaptation
bash scripts/train_stage1_align.sh

# Stage IIa: single-image SFT (LoRA), then merge
bash scripts/train_stage2_sft.sh
python scripts/merge_lora.py \
  --base-model checkpoints/stage1_align_ultrasound \
  --adapter checkpoints/stage2_sft_ultrasound_lora \
  --output checkpoints/stage2_sft_merged

# Stage IIb: native two-image warm-up (LoRA), then merge
bash scripts/train_stage2_multi_warmup.sh
python scripts/merge_lora.py \
  --base-model checkpoints/stage2_sft_merged \
  --adapter checkpoints/stage2_multi_warmup_lora \
  --output checkpoints/stage2_multi_warmup_merged

# Stage IIc: full cross-view evidence grounding (LoRA), then merge
bash scripts/train_stage2_multi_sft.sh
python scripts/merge_lora.py \
  --base-model checkpoints/stage2_multi_warmup_merged \
  --adapter checkpoints/stage2_multi_sft_ultrasound_lora \
  --output checkpoints/stage2_multi_sft_merged

# Stage III: clinically aware preference alignment
bash scripts/train_dpo.sh
```

The paper experiments used two 48 GB GPUs. The launchers expose batch size, gradient accumulation, sequence length, GPU count, and checkpoint paths through environment variables; see [the full reproduction guide](docs/REPRODUCTION.md).

### 4. Generate a report

After merging the final LoRA adapter:

```bash
python scripts/infer.py \
  --model checkpoints/cameo-bmvc2026 \
  --images examples/view_a.png examples/view_b.png \
  --prompt "Generate a concise ultrasound report using only visible evidence."
```

### 5. Evaluate

```bash
# Lexical metrics: BLEU-1, ROUGE-1/L, METEOR, BERTScore
TEST_JSONL=data2/US_test/us_test_grounded_report.json \
PRED_FILE=outputs/predictions.jsonl \
bash llava/eval2/score_report.sh

# Evidence-grounded clinical error evaluation
PRED_JSON=outputs/predictions.jsonl \
TEMPLATE_JSON=data2/US_test/us_test_meta.jsonl \
IMAGE_ROOT=data2 \
bash llava/eval2/run_clinical_eval.sh
```

## Reproducing CAMEO

The concise commands above assume prepared data and merged checkpoints. For a clean deployment, follow:

1. [Environment and hardware](docs/REPRODUCTION.md#1-environment-and-hardware)
2. [Data preparation](docs/REPRODUCTION.md#2-prepare-the-data)
3. [Evidence distillation](docs/REPRODUCTION.md#3-build-evidence-grounded-supervision)
4. [Three-stage training](docs/REPRODUCTION.md#4-train-cameo)
5. [Inference and evaluation](docs/REPRODUCTION.md#5-inference-and-evaluation)
6. [Troubleshooting](docs/REPRODUCTION.md#6-troubleshooting)

## Repository layout

```text
.
├── assets/                  # README and paper figures
├── configs/data/            # Portable data-source templates
├── data2/                   # Conversion and evidence-distillation tools
├── docs/                    # Reproduction and data-format documentation
├── llava/
│   ├── model/               # LLaVA-Med model components
│   ├── train/               # Stage I/II SFT and Stage III DPO
│   └── eval2/               # Text and clinical evaluation
├── paper/                   # BMVC 2026 paper
├── scripts/                 # Portable launch, merge, inference, and checks
├── .env.example
└── pyproject.toml
```

## Citation

If this work is useful in your research, please cite:

```bibtex
@inproceedings{yang2026cameo,
  title     = {Beyond Report Imitation: Clinically Aware Multi-Image Ultrasound Report Generation from Visible Evidence},
  author    = {Yang, Yuchen and Wang, Xin and Wang, Lufan and Pan, Yinghong and Feng, Yujuan and Yang, Yuqing},
  booktitle = {British Machine Vision Conference},
  year      = {2026}
}
```

## Acknowledgements

This project builds on [LLaVA-Med](https://github.com/microsoft/LLaVA-Med) and the broader LLaVA ecosystem. The study uses PubMedVision-US for ultrasound instruction tuning and USReport as the source for evidence-grounded supervision construction.

This research was supported by the National Natural Science Foundation of China (grants 82202299, 62203060, and 62403492).

## Contact

For research questions, reproduction issues, or release updates, please open a GitHub issue or contact **Yuchen Yang** at `3319733548@bupt.edu.cn`.

