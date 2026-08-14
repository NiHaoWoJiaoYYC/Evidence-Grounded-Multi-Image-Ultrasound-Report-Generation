# CAMEO reproduction guide

This guide turns the repository into a portable, end-to-end research pipeline. It covers environment setup, source-data conversion, evidence distillation, three-stage model alignment, inference, and evaluation.

The public repository does not redistribute raw clinical ultrasound data, derived supervision files, or model checkpoints. Commands below therefore assume that you have obtained the source datasets under their respective licenses and updated the local paths.

## 1. Environment and hardware

### Reference setup

The BMVC 2026 experiments used:

- 2 modified NVIDIA RTX 4090 GPUs, 48 GB each;
- a frozen visual encoder;
- a 7B LLaVA-Med initialization;
- BF16, gradient checkpointing, and LoRA for Stage II/III.

Other GPUs can be used by lowering `MAX_LENGTH`, increasing `GRAD_ACCUM`, or reducing the per-device batch size. Exact memory use depends on the image resolution, number of views, sequence length, and whether a merged or LoRA checkpoint is loaded.

### Install

```bash
git clone https://github.com/NiHaoWoJiaoYYC/Evidence-Grounded-Multi-Image-Ultrasound-Report-Generation.git
cd Evidence-Grounded-Multi-Image-Ultrasound-Report-Generation

conda create -n cameo python=3.10 -y
conda activate cameo

# Choose the wheel matching your local CUDA version.
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[train,eval]"

cp .env.example .env
```

Edit `.env`, then run:

```bash
python scripts/check_setup.py
```

The checker reports missing Python packages, unavailable GPUs, absent data configurations, and accidentally empty required paths. Warnings about data files are expected before data preparation.

### Secrets

Evidence distillation and clinical evaluation can call an OpenAI-compatible API. Store credentials only in `.env` or your shell:

```bash
export DASHSCOPE_API_KEY="..."
export OPENAI_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
export JUDGE_MODEL="qwen3.6-plus"
```

The `.env` file is ignored by Git. Never place keys directly in shell scripts or JSON data.

## 2. Prepare the data

### Expected layout

One practical layout is:

```text
data2/
├── Liver_report/
├── Mammary_report/
├── Thyroid_report/
├── US_image/                 # merged image root
├── US_json/                  # converted train/val/test files
├── US_json3/                 # distilled SFT / preference files
└── US_test/                  # distilled test metadata and targets
```

See [DATA_FORMAT.md](DATA_FORMAT.md) for exact JSON schemas.

### Merge image folders

```bash
python data2/merge_us_images.py \
  --root data2 \
  --src Liver_report Mammary_report Thyroid_report \
  --out US_image
```

### Validate raw references

```bash
python data2/check_premerge_json_vs_images.py \
  --jsons data2/new_Liver2.json data2/new_Mammary2.json data2/new_Thyroid2.json \
  --root data2 \
  --show_split
```

Resolve missing images, duplicated study IDs, and split leakage before continuing.

### Convert to LLaVA multi-image format

```bash
python data2/merge_to_llava_multimage.py \
  --jsons data2/new_Liver2.json data2/new_Mammary2.json data2/new_Thyroid2.json \
  --image_dir data2/US_image \
  --out data2/US_json/llava_merged.json \
  --write_by_split

python data2/dedup_llava_merged.py \
  --in data2/US_json/llava_merged.json \
  --out data2/US_json/llava_merged_dedup.json \
  --write_by_split

python data2/count_llava_stats.py \
  --jsons data2/US_json/llava_merged_dedup.json \
  --image_dir data2/US_image
```

### Configure training sources

Copy the templates and replace every example path with your local path:

```bash
for name in \
  stage1_sources \
  stage2_sources \
  stage2_multi_warmup_sources \
  stage2_multi_sources
do
  cp "configs/data/${name}.example.json" "configs/data/${name}.json"
done
```

Each source entry accepts `name`, `data_path`, `image_root`, `sample_ratio`, `max_samples`, `shuffle`, and an optional `split`.

## 3. Build evidence-grounded supervision

### Training-set evidence distillation

```bash
python data2/ultrasound_distill_full.py \
  --in_json data2/US_json3/US_train1.json \
  --image_root data2 \
  --out_meta_jsonl data2/US_json3/us_full_meta.jsonl \
  --out_agg_json data2/US_json3/us_full_agg.json \
  --out_sft_json data2/US_json3/us_full_sft.json \
  --out_pref_json data2/US_json3/us_full_pref.json \
  --out_reward_json data2/US_json3/us_full_reward.json \
  --base_url "${OPENAI_BASE_URL}" \
  --model "${JUDGE_MODEL}" \
  --workers 24
```

The pipeline decomposes reports into atomic points, runs role-separated visibility verification, resolves disagreements, and reconstructs trusted evidence. Inspect the metadata file before using any generated target for training.

### Test-set evidence distillation

```bash
python data2/ultrasound_test_distill.py \
  --in_json data2/US_json/US_test.json \
  --image_root data2 \
  --out_meta_jsonl data2/US_test/us_test_meta.jsonl \
  --out_test_vqa_json data2/US_test/us_test_vqa.json \
  --out_grounded_report_json data2/US_test/us_test_grounded_report.json \
  --base_url "${OPENAI_BASE_URL}" \
  --model "${JUDGE_MODEL}" \
  --workers 24
```

Do not tune prompts or filtering thresholds on the held-out test outputs.

### Audit checklist

Before training, verify:

- image paths resolve and each study contains the intended number of views;
- train, validation, and test groups are disjoint at study level;
- visible, partially visible, unsupported, and excluded point counts are plausible;
- rejected preference responses correspond to the declared `neg_type`;
- no patient identifiers or credentials appear in exported JSON/JSONL files.

## 4. Train CAMEO

All launchers read `.env` through `scripts/common.sh`. Any variable can also be overridden for one command:

```bash
NPROC_PER_NODE=1 CUDA_VISIBLE_DEVICES=0 MAX_LENGTH=1024 bash scripts/train_stage1_align.sh
```

### Stage I: ultrasound domain adaptation

```bash
bash scripts/train_stage1_align.sh
```

Default output: `checkpoints/stage1_align_ultrasound`.

### Stage IIa: single-image SFT

```bash
bash scripts/train_stage2_sft.sh

python scripts/merge_lora.py \
  --base-model checkpoints/stage1_align_ultrasound \
  --adapter checkpoints/stage2_sft_ultrasound_lora \
  --output checkpoints/stage2_sft_merged
```

Merging is required because the next training entry point accepts one model path, whereas LoRA training saves an adapter separately from its base checkpoint.

### Stage IIb: native two-image warm-up

```bash
bash scripts/train_stage2_multi_warmup.sh

python scripts/merge_lora.py \
  --base-model checkpoints/stage2_sft_merged \
  --adapter checkpoints/stage2_multi_warmup_lora \
  --output checkpoints/stage2_multi_warmup_merged
```

Warm-up prioritizes aggregated cross-view VQA and relaxes strict image-count filtering to surface malformed records before full SFT.

### Stage IIc: cross-view evidence grounding

```bash
bash scripts/train_stage2_multi_sft.sh

python scripts/merge_lora.py \
  --base-model checkpoints/stage2_multi_warmup_merged \
  --adapter checkpoints/stage2_multi_sft_ultrasound_lora \
  --output checkpoints/stage2_multi_sft_merged
```

This stage uses strict two-image inputs and prioritizes cross-view coreference, comparison, point verification, refusal, and aggregated report supervision.

### Stage III: clinically aware preference alignment

```bash
bash scripts/train_dpo.sh

python scripts/merge_lora.py \
  --base-model checkpoints/stage2_multi_sft_merged \
  --adapter checkpoints/stage3_multi_dpo/final \
  --output checkpoints/cameo-bmvc2026
```

The DPO split is performed at study level. Recommended filtering removes weak preference pairs while retaining diagnostic overreach, polarity flips, unsupported visibility, template overcompletion, image-condition mismatch, and meaningful omissions.

### Reproducibility record

For every run, save:

- the exact Git commit;
- `.env` with credentials removed;
- data-config JSON files;
- package versions and CUDA driver information;
- random seed and study-level split manifest;
- training logs and the model/adapter lineage used at each merge.

## 5. Inference and evaluation

### Single-case inference

```bash
python scripts/infer.py \
  --model checkpoints/cameo-bmvc2026 \
  --images /path/to/view_a.png /path/to/view_b.png \
  --prompt "Generate a concise ultrasound report using only visible evidence." \
  --max-new-tokens 256
```

The script validates image paths, inserts one `<image>` token per view, and prints the decoded continuation only.

### Text metrics

```bash
TEST_JSONL=data2/US_test/us_test_grounded_report.json \
PRED_FILE=outputs/predictions.jsonl \
RUN_NAME=cameo \
OUT_DIR=outputs/metrics \
bash llava/eval2/score_report.sh
```

The evaluator reports BLEU-1, ROUGE-1, ROUGE-L, METEOR, and BERTScore. These metrics measure agreement with distilled grounded targets; they are not independent measures of clinical safety.

### Clinical error evaluation

```bash
PRED_JSON=outputs/predictions.jsonl \
TEMPLATE_JSON=data2/US_test/us_test_meta.jsonl \
IMAGE_ROOT=data2 \
OUT_DIR=outputs/clinical_eval/cameo \
bash llava/eval2/run_clinical_eval.sh
```

The judge emits structured evidence-unit labels. The evaluator then deterministically computes MissScore, MisdiagScore, OverdiagScore, and their weighted ClinicalScore. Keep prompts, model version, decoding settings, and evidence templates fixed across compared systems.

## 6. Troubleshooting

### Out of memory

- lower `MAX_LENGTH` from 4096/2048 to 1024;
- set `PER_DEVICE_BATCH_SIZE=1`;
- increase `GRAD_ACCUM` to preserve effective batch size;
- keep gradient checkpointing enabled;
- use fewer visible GPUs and update `NPROC_PER_NODE` consistently.

### `Expected exactly 2 images`

Check the `images` list and the number of `<image>` placeholders. Run data validation before setting `STRICT_IMAGE_COUNT=1`.

### A merged checkpoint will not load

Confirm that:

- `--base-model` is the exact checkpoint from which the adapter was trained;
- the adapter contains `adapter_config.json`;
- processor/tokenizer files exist in either the adapter or base directory;
- `transformers` and `peft` versions match the environment used for training.

### Clinical evaluation returns authentication errors

Ensure `DASHSCOPE_API_KEY` is exported or present in the ignored `.env` file. Never put the key back into a committed shell script.

### Scores differ across runs

Check study-level split manifests, prompt language, model revision, generation parameters, translation policy, and the exact evidence template. LLM-assisted evaluation must be run with a fixed judge and deterministic settings for fair comparisons.

