# Data formats

CAMEO separates raw studies, evidence-grounded SFT records, preference pairs, and evaluation templates. This document specifies the public interfaces used by the training and evaluation code.

## 1. Source configuration

Training entry points accept a JSON list through `--data_config`:

```json
[
  {
    "name": "usreport-distilled",
    "data_path": "data2/US_json3/us_full_sft.json",
    "image_root": "data2",
    "sample_ratio": 1.0,
    "max_samples": null,
    "shuffle": true
  }
]
```

Relative image paths in each sample are joined to `image_root`. Source files may be JSON arrays or JSONL.

## 2. Multi-image SFT record

```json
{
  "id": "study_0001_report",
  "study_id": "study_0001",
  "images": [
    "US_image/study_0001_view_a.png",
    "US_image/study_0001_view_b.png"
  ],
  "qa_type": "grounded_report",
  "conversations": [
    {
      "from": "human",
      "value": "<image>\n<image>\nGenerate a concise report using only visible evidence."
    },
    {
      "from": "gpt",
      "value": "The liver echogenicity is increased. No focal lesion is visible in the provided views."
    }
  ]
}
```

Supported `qa_type` values include `point_vqa`, `coref_vqa`, `comparison_vqa`, `refusal_vqa`, `aggregated_vqa`, and `grounded_report`. The number of image placeholders should match the number of images when native multi-image handling is enabled.

## 3. Preference pair

```json
{
  "id": "study_0001_pref_01",
  "study_id": "study_0001",
  "image": [
    "US_image/study_0001_view_a.png",
    "US_image/study_0001_view_b.png"
  ],
  "prompt": "Generate a concise ultrasound report using only visible evidence.",
  "chosen": "A hypoechoic nodule with clear margins is visible in the left axillary view.",
  "rejected": "No abnormal axillary lymph node is seen.",
  "neg_type": "omission",
  "affected_point_ids": ["P3", "P4"],
  "preference_strength": 0.95,
  "difficulty_weight": 1.0
}
```

The DPO loader expects the image list under `image` (singular), plus non-empty `prompt`, `chosen`, and `rejected` fields. Optional weights are multiplied when `--use_pair_weights` is enabled.

## 4. Trusted evidence metadata

The distillation pipeline exports study-level metadata similar to:

```json
{
  "study_id": "study_0001",
  "images": ["...view_a.png", "...view_b.png"],
  "raw_report": "...",
  "atomic_points": [
    {
      "point_id": "P1",
      "text": "Liver echogenicity is increased.",
      "visibility": "visible",
      "support_source": "both",
      "visual_cue": "Diffuse increased parenchymal echogenicity"
    }
  ],
  "trusted_visible_evidence": ["P1"],
  "unsupported_points": [],
  "coverage": 1.0
}
```

Actual teacher outputs may contain additional audit fields, debate rationales, and exclusion reasons. Downstream code should rely on stable identifiers and structured labels rather than free-form rationale text.

## 5. Prediction JSONL

Evaluation scripts accept one JSON object per line. Keep a stable study identifier and the generated report:

```json
{"id": "study_0001", "prediction": "The liver echogenicity is increased..."}
```

If your inference runner uses a different prediction field, normalize it before evaluation and record the transformation.

## 6. Privacy and release policy

- Remove names, dates, accession numbers, hospital identifiers, and burned-in image annotations that can identify a patient.
- Preserve study-level grouping when splitting data.
- Do not publish raw clinical images or derived text unless the source license, consent, and institutional approvals permit redistribution.
- Review teacher-generated content before release; generated supervision can reproduce sensitive strings from its inputs.
- Store API keys only in local environment variables.

