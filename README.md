<div align="center">

# Evidence-Grounded Multi-Image Ultrasound Report Generation

<p align="center">
  A research codebase for building ultrasound-specialized multimodal models with
  evidence distillation, staged fine-tuning, multi-image reasoning, and clinically aware preference alignment.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Transformers-4.36+-FFD21E?logo=huggingface&logoColor=black" alt="Transformers">
  <img src="https://img.shields.io/badge/Medical%20VLM-Ultrasound-2E8B57" alt="Ultrasound">
  <img src="https://img.shields.io/badge/Framework-LLaVA--Med-blueviolet" alt="LLaVA-Med">
</p>

</div>

---

## Overview

This repository extends **LLaVA-Med** for **multi-image ultrasound report generation**.
The central idea is simple: the original ultrasound report often contains content that is **not fully supported by the archived image pair**, which makes naive report imitation unreliable. Instead of learning from raw report text directly, this project builds an **evidence-grounded pipeline** that first distils visually supported findings, then uses those grounded targets for supervised fine-tuning and preference optimisation.

In practice, the repository supports four tightly connected workflows:

1. **Dataset preparation** for ultrasound image-report pairs in LLaVA-style format.
2. **Evidence distillation** to extract clinically meaningful findings that are visually supportable from the available images.
3. **Stage-wise training** from projector alignment to multi-image supervised fine-tuning and DPO-based preference alignment.
4. **Evaluation** with both standard text-generation metrics and clinically oriented LLM-assisted error analysis.

---

## What this project does

### Evidence-grounded supervision instead of raw text imitation
The codebase is designed around the observation that ultrasound reports may include template text, prior knowledge, or clinically inferred statements that are not always directly visible in the provided image pair. To reduce this mismatch, the pipeline converts raw reports into grounded supervision such as:

- visible finding points,
- grounded report-style targets,
- aggregated VQA samples,
- comparison and coreference reasoning samples,
- refusal samples for unsupported claims,
- preference pairs for clinical alignment.

### Native multi-image training
Unlike many single-image medical VLM workflows, this repository explicitly supports **native two-image ultrasound inputs**, with strict image-count control, study-level sampling, and curriculum-style warm-up before full multi-image SFT.

### Clinically aware alignment
The DPO stage is not built from random preference pairs. It is constructed with targeted negative types such as:

- diagnostic overreach,
- unsupported visibility,
- polarity flip,
- omission,
- template overcompletion,
- image-condition mismatch.

This makes the alignment stage more relevant to real clinical failure modes.

---

## Pipeline at a glance

```mermaid
flowchart LR
    A[Raw ultrasound images + reports] --> B[Data conversion to LLaVA format]
    B --> C[Evidence distillation]
    C --> D1[Grounded SFT targets]
    C --> D2[Aggregated VQA warm-up data]
    C --> D3[Preference pairs for DPO]
    D1 --> E1[Stage 2 SFT]
    D2 --> E0[Multi-image warm-up]
    E0 --> E1
    E1 --> E2[Stage 3 DPO alignment]
    E2 --> F[Automatic + clinical evaluation]
```

---

## Repository structure

```text
.
├── pyproject.toml
├── scripts/
│   ├── train_stage1_align.sh
│   ├── train_stage2_sft.sh
│   ├── train_stage2_multi_warmup.sh
│   ├── train_stage2_multi_sft.sh
│   └── train_dpo.sh
├── data2/
│   ├── merge_us_images.py
│   ├── check_premerge_json_vs_images.py
│   ├── convert_to_llava.py
│   ├── merge_to_llava_multimage.py
│   ├── dedup_llava_merged.py
│   ├── count_llava_stats.py
│   ├── rebuild_us_train_kimi.py
│   ├── ultrasound_distill_full.py
│   ├── ultrasound_test_distill.py
│   ├── run_distill.sh
│   └── run_test_distill.sh
└── llava/
    ├── conversation.py
    ├── constants.py
    ├── mm_utils.py
    ├── utils.py
    ├── model/
    │   ├── builder.py
    │   ├── llava_arch.py
    │   ├── language_model/
    │   │   └── llava_mistral.py
    │   ├── multimodal_encoder/
    │   │   ├── builder.py
    │   │   └── clip_encoder.py
    │   └── multimodal_projector/
    │       └── builder.py
    ├── train/
    │   ├── llava_med_data.py
    │   ├── llava_med_multi_data.py
    │   ├── llava_med_train_utils.py
    │   ├── train_stage1_align.py
    │   ├── train_stage2_sft.py
    │   ├── train_stage2_multi_sft.py
    │   ├── llava_med_dpo_train.py
    │   └── llava_med_dpo_train2.py
    └── eval2/
        ├── score_us_en.py
        ├── clinical_eval_api.py
        ├── score_report.sh
        ├── score_vqa.sh
        └── run_clinical_eval.sh
```

### Key modules

| Module | Purpose |
|---|---|
| `data2/` | Data cleaning, image merging, LLaVA-format conversion, evidence distillation, and dataset statistics |
| `llava/train/` | Dataset builders, collators, staged training scripts, and DPO training |
| `llava/model/` | LLaVA-Med model wrappers, projector, vision encoder, and language model integration |
| `llava/eval2/` | Text metrics and LLM-assisted clinical evaluation |
| `scripts/` | Entry-point shell scripts for the main training stages |

---

## Environment setup

### 1. Create the environment

```bash
conda create -n llava-med-us python=3.10 -y
conda activate llava-med-us
```

Install PyTorch according to your CUDA version. For example:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. Install the project

```bash
pip install -e ".[train,eval]"
```

Some evaluation utilities may also require:

```bash
pip install nltk bert-score
```

### 3. Export API keys

Some distillation and clinical-evaluation scripts call OpenAI-compatible APIs.
Store credentials in environment variables instead of hard-coding them into scripts.

```bash
export DASHSCOPE_API_KEY="your_api_key_here"
export MOONSHOT_API_KEY="your_api_key_here"
```

---

## Data preparation

### 1. Merge ultrasound images into one folder

```bash
python data2/merge_us_images.py \
  --root data2 \
  --src Liver_report Mammary_report Thyroid_report \
  --out US_image
```

### 2. Check whether raw JSON image references are valid

```bash
python data2/check_premerge_json_vs_images.py \
  --jsons data2/new_Liver2.json data2/new_Mammary2.json data2/new_Thyroid2.json \
  --root data2 \
  --show_split
```

### 3. Convert raw reports to multi-image LLaVA format

```bash
python data2/merge_to_llava_multimage.py \
  --jsons data2/new_Liver2.json data2/new_Mammary2.json data2/new_Thyroid2.json \
  --image_dir data2/US_image \
  --out data2/US_json/llava_merged.json \
  --write_by_split
```

### 4. Deduplicate merged data

```bash
python data2/dedup_llava_merged.py \
  --in data2/US_json/llava_merged.json \
  --out data2/US_json/llava_merged_dedup.json \
  --write_by_split
```

### 5. Count dataset statistics

```bash
python data2/count_llava_stats.py \
  --jsons data2/US_json/llava_merged_dedup.json data2/US_json/llava_train.json data2/US_json/llava_val.json data2/US_json/llava_test.json \
  --image_dir data2/US_image
```

---

## Evidence distillation

This project uses teacher-model distillation to transform original reports into **visually grounded supervision**.
The output is not just one cleaned report file: it exports multiple training-ready targets for warm-up, SFT, preference learning, and evaluation.

### Full training-set distillation

```bash
python data2/ultrasound_distill_full.py \
  --in_json data2/US_json3/US_train1.json \
  --image_root data2 \
  --out_meta_jsonl data2/US_json3/us_full_meta.jsonl \
  --out_agg_json data2/US_json3/us_full_agg.json \
  --out_sft_json data2/US_json3/us_full_sft.json \
  --out_pref_json data2/US_json3/us_full_pref.json \
  --out_reward_json data2/US_json3/us_full_reward.json \
  --base_url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --model qwen3.6-plus \
  --workers 24
```

### Test-set distillation

```bash
python data2/ultrasound_test_distill.py \
  --in_json data2/US_json/US_test.json \
  --image_root data2 \
  --out_meta_jsonl data2/US_test/us_test_meta.jsonl \
  --out_test_vqa_json data2/US_test/us_test_vqa.json \
  --out_grounded_report_json data2/US_test/us_test_grounded_report.json \
  --base_url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --model qwen3.6-plus \
  --workers 24
```

### Main distillation outputs

| Output | Description |
|---|---|
| `us_full_meta.jsonl` | Per-study structured evidence metadata |
| `us_full_agg.json` | Aggregated VQA samples for warm-up or alignment-style training |
| `us_full_sft.json` | Grounded report-style and reasoning-oriented SFT data |
| `us_full_pref.json` | Preference pairs for DPO training |
| `us_full_reward.json` | Claim-aware reward supervision |

---

## Training

The repository follows a staged training pipeline.

```text
Stage 1  -> projector-only ultrasound concept alignment
Stage 2  -> single-image supervised fine-tuning
Warm-up  -> native two-image adaptation with aggregated VQA
Stage 2+ -> full multi-image supervised fine-tuning
Stage 3  -> DPO preference alignment
```

### Stage 1: projector-only alignment

```bash
bash scripts/train_stage1_align.sh
```

This stage freezes the base model and updates only projector-related parameters.

### Stage 2: single-image SFT

```bash
bash scripts/train_stage2_sft.sh
```

This stage uses stitched or single-image inputs for ultrasound report/VQA supervision.

### Multi-image warm-up

```bash
bash scripts/train_stage2_multi_warmup.sh
```

This stage helps the model adapt from single-image behaviour to native two-image inputs before full multi-image SFT.

### Full multi-image SFT

```bash
bash scripts/train_stage2_multi_sft.sh
```

This stage enables native two-image instruction tuning with study-level control, strict image-count filtering, and multi-type QA supervision.

### DPO preference alignment

```bash
bash scripts/train_dpo.sh
```

This stage applies clinically aware preference learning using targeted negative samples such as diagnostic overreach, unsupported visibility, and omission.

---

## Quick start: minimal training route

If you want to run the main pipeline with the fewest decisions, the recommended order is:

```bash
bash scripts/train_stage1_align.sh
bash scripts/train_stage2_sft.sh
bash scripts/train_stage2_multi_warmup.sh
bash scripts/train_stage2_multi_sft.sh
bash scripts/train_dpo.sh
```

---

## Evaluation

### 1. Standard text-generation metrics

```bash
bash llava/eval2/score_report.sh
```

This computes common generation metrics such as:

- BLEU-1
- ROUGE-1 F1
- ROUGE-L F1
- METEOR
- BERTScore

### 2. Clinical error evaluation

```bash
bash llava/eval2/run_clinical_eval.sh
```

The LLM-assisted clinical evaluation script is designed to analyse model outputs from a clinical perspective, focusing on failure modes such as:

- omission of visible findings,
- incorrect diagnosis,
- unsupported additions,
- clinically unsafe overstatement.

---

## Notes before running

### Path configuration
The provided shell scripts contain **environment-specific absolute paths** from the original training environment.
Before running them on your own machine, update:

- `PROJECT_DIR`
- `MODEL`
- `OUT_DIR`
- dataset JSON paths
- image root paths
- API-related environment variables

### Data and checkpoints
This repository is a **research code release**. Raw clinical ultrasound data and large checkpoints may not be included in the public repository snapshot.
You should prepare your own dataset paths and pretrained checkpoints before launching training.

### DPO script caution
The bundled `train_dpo.sh` should be checked before direct execution, especially if you modify logging or experiment-management arguments.
Align the shell script with the current parser in `llava/train/llava_med_dpo_train.py` if needed.

---

## Recommended citation

If you use this repository in your research, please cite both the original LLaVA-Med work and this project.

```bibtex
@misc{llava_med,
  title        = {LLaVA-Med: Training a Large Language-and-Vision Assistant for Biomedicine in One Day},
  author       = {Chunyuan Li and Cliff Wong and Sheng Zhang and others},
  year         = {2023},
  archivePrefix= {arXiv},
  eprint       = {2306.00890}
}

@misc{evidence_grounded_ultrasound,
  title  = {Evidence-Grounded Multi-Image Ultrasound Report Generation},
  author = {Yang Yuchen},
  year   = {2026}
}
```

---

## Acknowledgements

This project builds on:

- **LLaVA-Med** for the biomedical multimodal foundation,
- **LLaVA / LLaVA-OneVision** for the broader multimodal design inspiration,
- open-source libraries including **PyTorch**, **Transformers**, **PEFT**, and **Accelerate**.

---

## Contact

If you are using this repository for research collaboration, reproduction, or extension, feel free to open an issue or adapt this README with your own dataset and checkpoint release details.
