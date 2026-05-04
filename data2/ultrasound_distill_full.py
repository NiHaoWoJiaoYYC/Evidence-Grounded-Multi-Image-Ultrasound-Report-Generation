#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Full distillation pipeline for 2-image ultrasound report-template data.

This script performs ONE teacher call per study and produces a unified meta JSONL
that contains BOTH:
1) grounded multi-image SFT supervision
2) preference-optimization supervision

Main outputs stored in meta JSONL per study:
- report_points
- visibility_judgement
- point_vqa
- coref_vqa
- comparison_vqa
- refusal_vqa
- aggregated_vqa
- report_style_chosen
- negative_candidates
- pairwise_preferences
- difficulty_weight

Then it rebuilds the following exports from the full meta JSONL:
- aggregated QA JSON (warm-up / alignment-style SFT)
- grounded multi-image SFT JSON
- preference JSON (for DPO / ORPO / KTO)
- reward JSON (claim-aware reward supervision)

Expected input sample format:
{
  "id": "...",
  "image": ["rel/path1.jpg", "rel/path2.jpg"],
  "conversations": [
    {"from": "human", "value": "..."},
    {"from": "gpt", "value": "report text here"}
  ],
  "source": "...",   # optional
  "split": "train"   # optional
}
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import random
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from openai import OpenAI
from tqdm import tqdm


# ============================================================
# Rate limit / concurrency
# ============================================================


def image_to_data_url(img_path: str) -> str:
    mime, _ = mimetypes.guess_type(img_path)
    if mime is None:
        mime = "image/jpeg"
    with open(img_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


class RPMRateLimiter:
    """Sliding-window RPM limiter."""

    def __init__(self, rpm: int):
        self.rpm = int(rpm)
        self.lock = threading.Lock()
        self.ts = deque()

    def acquire(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                window = 60.0
                while self.ts and (now - self.ts[0]) >= window:
                    self.ts.popleft()

                if len(self.ts) < self.rpm:
                    self.ts.append(now)
                    return

                wait_s = window - (now - self.ts[0])
            time.sleep(max(0.01, wait_s))


GLOBAL_RPM_LIMIT = 500
GLOBAL_MAX_INFLIGHT = 50

rpm_limiter = RPMRateLimiter(GLOBAL_RPM_LIMIT)
inflight_sem = threading.Semaphore(GLOBAL_MAX_INFLIGHT)


def with_api_guard(fn):
    rpm_limiter.acquire()
    with inflight_sem:
        return fn()


# ============================================================
# I/O helpers
# ============================================================


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)



def load_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8-sig") as f:
        txt = f.read().strip()

    if not txt:
        return []

    if txt[0] == "[":
        data = json.loads(txt)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list: {path}")
        return data

    out: List[Dict[str, Any]] = []
    for line in txt.splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(json.loads(line))
    return out



def save_json(path: str, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)



def append_jsonl_locked(fp, lock: threading.Lock, obj: Any) -> None:
    line = json.dumps(obj, ensure_ascii=False) + "\n"
    with lock:
        fp.write(line)
        fp.flush()



def read_jsonl_done_ids_success_only(path: str, id_field: str = "id") -> Set[str]:
    if not os.path.exists(path):
        return set()

    done: Set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue

            if id_field in obj and isinstance(obj.get("result"), dict):
                done.add(str(obj[id_field]))
    return done



def load_success_meta_rows(path: str, id_field: str = "id") -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []

    rows_by_id: Dict[str, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue

            sid = str(obj.get(id_field, "")).strip()
            if sid and isinstance(obj.get("result"), dict):
                rows_by_id[sid] = obj

    return [rows_by_id[k] for k in sorted(rows_by_id.keys())]


# ============================================================
# Prompting & JSON parsing
# ============================================================

NEGATIVE_TYPES = [
    "unsupported_visibility",
    "template_overcompletion",
    "omission",
    "polarity_flip",
    "severity_flip",
    "organ_location_swap",
    "diagnostic_overreach",
    "image_condition_mismatch",
]


SYSTEM_PROMPT = """You are an assistant for full-spectrum ultrasound report grounding distillation.

You will be given:
- exactly two ultrasound images
- one report text from the same study

Your job is to build a unified grounded supervision package for BOTH:
1) grounded multi-image SFT
2) targeted preference optimization

Core objective:
Keep only information reasonably supported by the two images as positive grounded content,
while also constructing targeted negative candidates that reflect realistic error modes.

Hard rules:
1) Report faithfulness is mandatory.
   - Do NOT introduce organs, findings, severity, measurements, diagnoses, prognosis, recommendations,
     or clinical implications not explicitly present in the report unless the task explicitly asks for a
     negative candidate that is an intentional targeted perturbation.

2) Strict visual grounding is mandatory for all positive content.
   - A report point can be marked visible=true only if it is reasonably observable or verifiable from the two images.
   - If a statement requires Doppler/CDFI, spectral mode, additional scan planes, wider sweep, dynamic cine,
     measurements not shown, other views, or non-image context, mark it as NOT visible.

3) Placeholder preservation is mandatory.
   - Keep placeholders exactly as they appear, such as _2DS_, _Loc_, etc.
   - Never guess missing values.

4) Output must be valid JSON only.
   - No markdown, no explanation, no extra text.

5) visual_cue must remain purely visual and objective.
   - Allowed: echogenicity, shape, contour, boundary, internal echoes, posterior acoustic features,
     visible location cues, labeled structures, grayscale appearance, visible duct caliber impression.
   - Forbidden in visual_cue: "suggests", "indicates", "likely", "possible", "consistent with",
     diagnosis words unless they literally appear in the report point.

6) Multi-image SFT style:
   - Every SFT question must contain exactly two image tokens, one per line:
     "\\n<image>\\n<image>"
   - SFT answers must be short, objective, and in English.
   - No treatment advice, no differential diagnosis, no prognosis.
   - Only weak reasoning is allowed for comparison_vqa.

7) Preference branch style:
   - report_style_chosen must be written in concise ultrasound-report style.
   - It should NOT be a Q/A pair.
   - It should ONLY contain grounded visible content.
   - It must NOT over-complete into a full template when the images do not support that scope.
   - It may use scope-limiting wording such as "In the provided images" or equivalent.

8) Negative candidate construction:
   - Negatives must be realistic and targeted.
   - Do NOT generate random low-quality text.
   - Each negative should preferably change one dominant error mode.
   - Preserve as much correct context as possible.
   - Types to consider:
     a) unsupported_visibility
     b) template_overcompletion
     c) omission
     d) polarity_flip
     e) severity_flip
     f) organ_location_swap
     g) diagnostic_overreach
     h) image_condition_mismatch

9) Pairwise preferences:
   - chosen should always be report_style_chosen.
   - rejected should be one targeted negative.
   - Provide neg_type and linked point ids.
   - If a neg_type is not applicable, omit that pair instead of forcing it.

10) Difficulty weighting:
   - Assign a scalar difficulty_weight in [0.0, 1.0] reflecting how clinically relevant and non-trivial
     the current case is for preference learning.
   - Higher values should correspond to cases with meaningful visible findings, non-trivial unsupported content,
     or error-prone template mismatch risk.
"""



def build_user_prompt(modality: str, report_text: str) -> str:
    return f"""Input:
- modality: {modality}
- num_images: 2
- report_text:
{report_text}

Task Part A. Build the grounded claim skeleton.
1) Decompose the report into atomic report_points.
   - Split into 4-12 atomic points when possible.
   - Each point should express exactly one factual statement.
   - Keep wording close to the report.
   - Remove duplication.
   - Do not add facts.

2) For each report_point, produce visibility_judgement.
   Required fields:
   - id
   - visible: true/false
   - image_ref: "image_1" | "image_2" | "both" | "none"
   - visual_cue: short objective visual evidence phrase
   - reason_if_not_visible: short reason if unsupported
   - evidence: short supporting span from report_text

3) Compute:
   - visible_count
   - total_count
   - coverage_confidence = visible_count / total_count, rounded to 3 decimals

Task Part B. Build grounded multi-image SFT branch.
4) Generate point_vqa from visible points.
   - single-point grounded QA
   - one QA per visible point when possible
   - short, objective, English only
   - answer must faithfully paraphrase or extract from the report
   - include point_id, image_ref, question, answer, confidence, evidence

5) Generate coref_vqa.
   - ask which image / in which image / both images
   - only from visible points
   - English only
   - 1-4 items when possible

6) Generate comparison_vqa.
   - only when the two images provide complementary information
   - weak reasoning only
   - no diagnosis, no prognosis, no treatment
   - 0-3 items

7) Generate refusal_vqa.
   - only for clean unsupported cases
   - refusal answer must state that the finding cannot be determined from these two images alone
   - 0-3 items

8) Generate aggregated_vqa.
   - one short English summary QA for alignment / warm-up
   - summarize all visible content only
   - no added interpretation

Task Part C. Build preference branch.
9) Generate report_style_chosen.
   - concise ultrasound-report style
   - NOT Q/A format
   - MUST only contain visible grounded content
   - MUST sound more like an ultrasound findings section than the aggregated_vqa answer
   - MUST NOT over-complete into a full multi-organ template when unsupported
   - SHOULD remain conservative and image-scoped

10) Generate negative_candidates.
For each applicable negative type, produce one candidate:
- unsupported_visibility
- template_overcompletion
- omission
- polarity_flip
- severity_flip
- organ_location_swap
- diagnostic_overreach
- image_condition_mismatch

For each negative candidate, output:
- neg_type
- applicable: true/false
- text
- rationale_short
- affected_point_ids

Generation rules by neg_type:
- unsupported_visibility:
  add content from invisible report points that are plausible in the original report but unsupported by these two images.
- template_overcompletion:
  make the answer more template-like by adding unsupported normal-template content.
- omission:
  remove one or more important visible points from the chosen answer.
- polarity_flip:
  reverse a key polarity if applicable.
- severity_flip:
  alter severity if applicable.
- organ_location_swap:
  swap organ, side, or location if applicable.
- diagnostic_overreach:
  turn descriptive imaging findings into a stronger unsupported diagnosis or conclusion.
- image_condition_mismatch:
  write a statement that mismatches which image or image pair supports the content.

Each negative should be realistic, concise, and preserve as much correct context as possible.
If a category is not applicable, set applicable=false and text="".

11) Generate pairwise_preferences.
For each applicable negative candidate, create one pair:
- chosen = report_style_chosen
- rejected = corresponding negative text
- neg_type
- affected_point_ids
- preference_strength in [0.0, 1.0]
  where stronger values indicate a more clearly harmful negative

12) Generate difficulty_weight.
- Output a scalar in [0.0, 1.0].
- Use higher values for cases that are more clinically informative or more valuable for targeted preference learning.

Global formatting rules:
- Every SFT question must contain exactly:
  "\\n<image>\\n<image>"
- SFT answers: English only
- Preference texts: English only
- concise, objective, image-grounded
- no role-play
- no patient counseling
- no doctor-family dialogue style

Output JSON schema (STRICT):
{{
  "modality": "...",
  "report_points": [
    {{"id": "P1", "point": "..."}}
  ],
  "visibility_judgement": [
    {{
      "id": "P1",
      "visible": true,
      "image_ref": "image_1",
      "visual_cue": "...",
      "reason_if_not_visible": "",
      "evidence": "..."
    }}
  ],
  "coverage_confidence": 0.000,
  "visible_count": 0,
  "total_count": 0,
  "point_vqa": [
    {{
      "point_id": "P1",
      "image_ref": "image_1",
      "question": "What finding is visible in this image pair?\\n<image>\\n<image>",
      "answer": "...",
      "confidence": 0.0,
      "evidence": "..."
    }}
  ],
  "coref_vqa": [
    {{
      "point_id": "P1",
      "image_ref": "image_1",
      "question": "Which image shows the hypoechoic lesion?\\n<image>\\n<image>",
      "answer": "image_1 shows the hypoechoic lesion.",
      "confidence": 0.0,
      "evidence": "..."
    }}
  ],
  "comparison_vqa": [
    {{
      "point_ids": ["P1", "P2"],
      "image_ref": "both",
      "question": "Compared with image 1, what additional detail is visible in image 2?\\n<image>\\n<image>",
      "answer": "...",
      "confidence": 0.0,
      "evidence": "..."
    }}
  ],
  "refusal_vqa": [
    {{
      "point_id": "P4",
      "image_ref": "none",
      "unsupported_reason": "requires Doppler/CDFI",
      "question": "Can vascular flow be determined from these two images?\\n<image>\\n<image>",
      "answer": "It cannot be determined from these two images alone because Doppler/CDFI information is not provided.",
      "confidence": 0.0,
      "evidence": "..."
    }}
  ],
  "aggregated_vqa": {{
    "question": "What are the visible findings in this image pair?\\n<image>\\n<image>",
    "answer": "...",
    "visual_cue": "...; ...; ...",
    "evidence": "...",
    "confidence": 0.0
  }},
  "report_style_chosen": {{
    "text": "...",
    "linked_point_ids": ["P1", "P2"],
    "style_note": "grounded_report_style"
  }},
  "negative_candidates": [
    {{
      "neg_type": "unsupported_visibility",
      "applicable": true,
      "text": "...",
      "rationale_short": "adds unsupported content from invisible points",
      "affected_point_ids": ["P5", "P6"]
    }}
  ],
  "pairwise_preferences": [
    {{
      "chosen": "...",
      "rejected": "...",
      "neg_type": "unsupported_visibility",
      "affected_point_ids": ["P5", "P6"],
      "preference_strength": 0.8
    }}
  ],
  "difficulty_weight": 0.0
}}

Return JSON only.
"""



def extract_json_candidate(text: str) -> str:
    t = (text or "").strip()
    if "```" in t:
        blocks = []
        parts = t.split("```")
        for i in range(1, len(parts), 2):
            blocks.append(parts[i])
        if blocks:
            blocks = [b for b in blocks if "{" in b and "}" in b] or blocks
            t = max(blocks, key=len).strip()
            if t.lower().startswith("json"):
                t = t[4:].lstrip()

    l = t.find("{")
    r = t.rfind("}")
    if l != -1 and r != -1 and r > l:
        return t[l:r + 1]
    return t


# ============================================================
# Normalization
# ============================================================


def _clean_str(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()



def _to_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default



def _normalize_question(q: str) -> str:
    q = _clean_str(q)
    q = q.replace("<image>", "").strip()
    return f"{q}\n<image>\n<image>"



def _is_standard_unsupported_reason(reason: str) -> bool:
    r = _clean_str(reason).lower()
    standard_patterns = [
        "doppler",
        "cdfi",
        "spectral",
        "additional scan",
        "additional plane",
        "larger field of view",
        "broader field",
        "other views",
        "dynamic",
        "temporal",
        "cine",
        "measurement",
        "non-image context",
        "clinical history",
        "requires more views",
        "requires more planes",
        "requires wider sweep",
    ]
    return any(p in r for p in standard_patterns)



def normalize_counts(obj: Dict[str, Any]) -> Dict[str, Any]:
    jud = obj.get("visibility_judgement") or []
    total = len(jud)
    visible = sum(1 for x in jud if bool(x.get("visible")))
    obj["total_count"] = int(total)
    obj["visible_count"] = int(visible)
    obj["coverage_confidence"] = round(visible / total, 3) if total > 0 else 0.0

    cap = float(obj["coverage_confidence"])

    for key in ["point_vqa", "coref_vqa", "comparison_vqa", "refusal_vqa"]:
        arr = obj.get(key) or []
        if not isinstance(arr, list):
            obj[key] = []
            continue
        clean_arr = []
        for qa in arr:
            if not isinstance(qa, dict):
                continue
            qa["question"] = _normalize_question(qa.get("question", ""))
            qa["answer"] = _clean_str(qa.get("answer"))
            qa["evidence"] = _clean_str(qa.get("evidence"))
            qa["image_ref"] = _clean_str(qa.get("image_ref")) or "both"
            qa["confidence"] = min(_to_float(qa.get("confidence", 0.0), 0.0), cap)
            clean_arr.append(qa)
        obj[key] = clean_arr

    if isinstance(obj.get("aggregated_vqa"), dict):
        agg = obj["aggregated_vqa"]
        agg["question"] = _normalize_question(agg.get("question", ""))
        agg["answer"] = _clean_str(agg.get("answer"))
        agg["evidence"] = _clean_str(agg.get("evidence"))
        agg["visual_cue"] = _clean_str(agg.get("visual_cue"))
        agg["confidence"] = cap
    else:
        obj["aggregated_vqa"] = {}

    chosen = obj.get("report_style_chosen")
    if isinstance(chosen, dict):
        chosen["text"] = _clean_str(chosen.get("text"))
        chosen["style_note"] = _clean_str(chosen.get("style_note")) or "grounded_report_style"
        linked = chosen.get("linked_point_ids") or []
        chosen["linked_point_ids"] = [str(x).strip() for x in linked if str(x).strip()]
    else:
        obj["report_style_chosen"] = {"text": "", "linked_point_ids": [], "style_note": "grounded_report_style"}

    negs = obj.get("negative_candidates") or []
    clean_negs = []
    for neg in negs:
        if not isinstance(neg, dict):
            continue
        neg_type = _clean_str(neg.get("neg_type"))
        if neg_type not in NEGATIVE_TYPES:
            continue
        applicable = bool(neg.get("applicable"))
        text = _clean_str(neg.get("text")) if applicable else ""
        affected = neg.get("affected_point_ids") or []
        clean_negs.append(
            {
                "neg_type": neg_type,
                "applicable": applicable and bool(text),
                "text": text,
                "rationale_short": _clean_str(neg.get("rationale_short")),
                "affected_point_ids": [str(x).strip() for x in affected if str(x).strip()],
            }
        )
    existing_types = {x["neg_type"] for x in clean_negs}
    for nt in NEGATIVE_TYPES:
        if nt not in existing_types:
            clean_negs.append(
                {
                    "neg_type": nt,
                    "applicable": False,
                    "text": "",
                    "rationale_short": "",
                    "affected_point_ids": [],
                }
            )
    obj["negative_candidates"] = clean_negs

    prefs = obj.get("pairwise_preferences") or []
    clean_prefs = []
    for pr in prefs:
        if not isinstance(pr, dict):
            continue
        neg_type = _clean_str(pr.get("neg_type"))
        if neg_type not in NEGATIVE_TYPES:
            continue
        chosen_text = _clean_str(pr.get("chosen"))
        rejected_text = _clean_str(pr.get("rejected"))
        if not chosen_text or not rejected_text:
            continue
        affected = pr.get("affected_point_ids") or []
        clean_prefs.append(
            {
                "chosen": chosen_text,
                "rejected": rejected_text,
                "neg_type": neg_type,
                "affected_point_ids": [str(x).strip() for x in affected if str(x).strip()],
                "preference_strength": max(0.0, min(1.0, _to_float(pr.get("preference_strength", 0.5), 0.5))),
            }
        )

    if not clean_prefs:
        chosen_text = _clean_str(obj.get("report_style_chosen", {}).get("text"))
        if chosen_text:
            for neg in clean_negs:
                if neg["applicable"] and neg["text"]:
                    clean_prefs.append(
                        {
                            "chosen": chosen_text,
                            "rejected": neg["text"],
                            "neg_type": neg["neg_type"],
                            "affected_point_ids": neg["affected_point_ids"],
                            "preference_strength": 0.7,
                        }
                    )
    obj["pairwise_preferences"] = clean_prefs

    obj["difficulty_weight"] = max(0.0, min(1.0, _to_float(obj.get("difficulty_weight", 0.5), 0.5)))

    return obj


# ============================================================
# OpenAI / API
# ============================================================

_thread_local = threading.local()



def get_client(api_key: str, base_url: str) -> OpenAI:
    c = getattr(_thread_local, "client", None)
    if c is None:
        _thread_local.client = OpenAI(api_key=api_key, base_url=base_url)
        c = _thread_local.client
    return c



def repair_to_json(client: OpenAI, model: str, raw_text: str) -> Dict[str, Any]:
    repair_system = (
        "You are a JSON repair engine. "
        "Output ONLY a valid JSON object conforming to the user's schema. "
        "No markdown. No extra text."
    )
    repair_user = f"Fix into STRICT JSON object. Output JSON only.\n\nRAW_OUTPUT:\n{raw_text}"

    resp = with_api_guard(
        lambda: client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": repair_system},
                {"role": "user", "content": repair_user},
            ],
            temperature=0.1,
            response_format={"type": "json_object"},
            extra_body={"enable_thinking": False},
        )
    )
    txt = resp.choices[0].message.content or ""
    return json.loads(txt)



def try_chat_json(client: OpenAI, model: str, user_text: str, abs_imgs: List[str]) -> Dict[str, Any]:
    content: List[Dict[str, Any]] = []
    for p in abs_imgs:
        content.append({"type": "image_url", "image_url": {"url": image_to_data_url(p)}})
    content.append({"type": "text", "text": user_text})

    resp = with_api_guard(
        lambda: client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            temperature=0.1,
            response_format={"type": "json_object"},
            extra_body={"enable_thinking": False},
        )
    )

    text = resp.choices[0].message.content or ""
    cand = extract_json_candidate(text)
    try:
        return json.loads(cand)
    except Exception:
        return repair_to_json(client, model, text)


# ============================================================
# Dataset helpers
# ============================================================


def resolve_image_paths(image_root: str, rel_paths: List[str]) -> List[str]:
    out: List[str] = []
    for p in rel_paths:
        p = p.replace("\\", "/")
        absp = os.path.join(image_root, p)
        if not os.path.exists(absp):
            raise FileNotFoundError(f"Image not found: {absp}")
        out.append(absp)
    return out



def get_report_text(sample: Dict[str, Any]) -> str:
    conv = sample.get("conversations") or []
    for m in conv:
        if isinstance(m, dict) and m.get("from") == "gpt":
            return str(m.get("value") or "").strip()
    return ""


# ============================================================
# Retry helpers
# ============================================================


def is_retryable_error(msg: str) -> bool:
    m = (msg or "").lower()
    keys = [
        "rate limit", "429", "temporarily", "timeout", "timed out",
        "connection", "502", "503", "504", "server"
    ]
    return any(k in m for k in keys)



def with_retries(fn, max_tries: int = 5, base_sleep: float = 0.8) -> Any:
    last_err: Optional[Exception] = None
    for i in range(max_tries):
        try:
            return fn()
        except Exception as e:
            last_err = e
            msg = str(e)
            if i == max_tries - 1 or not is_retryable_error(msg):
                raise
            sleep_s = base_sleep * (2 ** i) + random.uniform(0, 0.3)
            time.sleep(sleep_s)
    raise last_err  # pragma: no cover


# ============================================================
# Export helpers
# ============================================================


def make_training_item(
    *,
    item_id: str,
    study_id: str,
    qa_type: str,
    rel_imgs: List[str],
    modality: str,
    split: str,
    coverage_confidence: float,
    visible_count: int,
    total_count: int,
    question: str,
    answer: str,
    confidence: float,
    image_ref: str = "both",
    evidence: str = "",
    visual_cue: str = "",
    point_id: Optional[str] = None,
    point_ids: Optional[List[str]] = None,
    unsupported_reason: str = "",
) -> Dict[str, Any]:
    item: Dict[str, Any] = {
        "id": item_id,
        "study_id": study_id,
        "qa_type": qa_type,
        "image": rel_imgs,
        "source": modality,
        "split": split or "train",
        "coverage_confidence": coverage_confidence,
        "visible_count": visible_count,
        "total_count": total_count,
        "image_ref": image_ref,
        "confidence": confidence,
        "evidence": evidence,
        "visual_cue": visual_cue,
        "conversations": [
            {"from": "human", "value": question},
            {"from": "gpt", "value": answer},
        ],
    }
    if point_id:
        item["point_id"] = point_id
    if point_ids:
        item["point_ids"] = point_ids
    if unsupported_reason:
        item["unsupported_reason"] = unsupported_reason
    return item



def make_preference_item(
    *,
    item_id: str,
    study_id: str,
    rel_imgs: List[str],
    modality: str,
    split: str,
    coverage_confidence: float,
    visible_count: int,
    total_count: int,
    prompt: str,
    chosen: str,
    rejected: str,
    neg_type: str,
    affected_point_ids: List[str],
    preference_strength: float,
    difficulty_weight: float,
) -> Dict[str, Any]:
    return {
        "id": item_id,
        "study_id": study_id,
        "image": rel_imgs,
        "source": modality,
        "split": split or "train",
        "coverage_confidence": coverage_confidence,
        "visible_count": visible_count,
        "total_count": total_count,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "neg_type": neg_type,
        "affected_point_ids": affected_point_ids,
        "preference_strength": preference_strength,
        "difficulty_weight": difficulty_weight,
    }



def make_reward_item(
    *,
    study_id: str,
    rel_imgs: List[str],
    modality: str,
    split: str,
    obj: Dict[str, Any],
) -> Dict[str, Any]:
    visible_ids = []
    invisible_ids = []
    visible_claims = []
    invisible_claims = []

    point_map = {p.get("id"): p.get("point", "") for p in (obj.get("report_points") or []) if isinstance(p, dict)}
    for x in obj.get("visibility_judgement") or []:
        if not isinstance(x, dict):
            continue
        pid = _clean_str(x.get("id"))
        txt = _clean_str(point_map.get(pid))
        entry = {
            "point_id": pid,
            "point": txt,
            "image_ref": _clean_str(x.get("image_ref")),
            "evidence": _clean_str(x.get("evidence")),
            "visual_cue": _clean_str(x.get("visual_cue")),
            "reason_if_not_visible": _clean_str(x.get("reason_if_not_visible")),
        }
        if bool(x.get("visible")):
            visible_ids.append(pid)
            visible_claims.append(entry)
        else:
            invisible_ids.append(pid)
            invisible_claims.append(entry)

    negs = []
    for n in obj.get("negative_candidates") or []:
        if not isinstance(n, dict):
            continue
        if bool(n.get("applicable")) and _clean_str(n.get("text")):
            negs.append(
                {
                    "neg_type": _clean_str(n.get("neg_type")),
                    "text": _clean_str(n.get("text")),
                    "affected_point_ids": [str(x).strip() for x in (n.get("affected_point_ids") or []) if str(x).strip()],
                }
            )

    return {
        "id": study_id,
        "image": rel_imgs,
        "source": modality,
        "split": split or "train",
        "coverage_confidence": _to_float(obj.get("coverage_confidence", 0.0), 0.0),
        "visible_count": int(obj.get("visible_count", 0) or 0),
        "total_count": int(obj.get("total_count", 0) or 0),
        "difficulty_weight": _to_float(obj.get("difficulty_weight", 0.5), 0.5),
        "visible_point_ids": visible_ids,
        "invisible_point_ids": invisible_ids,
        "visible_claims": visible_claims,
        "invisible_claims": invisible_claims,
        "report_style_chosen": _clean_str(obj.get("report_style_chosen", {}).get("text")),
        "negative_candidates": negs,
    }



def build_export_items(
    *,
    sid: str,
    rel_imgs: List[str],
    modality: str,
    split: str,
    obj: Dict[str, Any],
    min_coverage: float,
    min_qa_conf: float,
    pref_prompt: str,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    coverage = _to_float(obj.get("coverage_confidence", 0.0), 0.0)
    visible_count = int(obj.get("visible_count", 0) or 0)
    total_count = int(obj.get("total_count", 0) or 0)
    difficulty_weight = _to_float(obj.get("difficulty_weight", 0.5), 0.5)

    agg_item: Optional[Dict[str, Any]] = None
    sft_items: List[Dict[str, Any]] = []
    pref_items: List[Dict[str, Any]] = []
    reward_item = make_reward_item(study_id=sid, rel_imgs=rel_imgs, modality=modality, split=split, obj=obj)

    seen_sft = set()
    seen_pref = set()

    def add_sft_item(
        qa_type: str,
        idx: int,
        qa: Dict[str, Any],
        *,
        point_id: Optional[str] = None,
        point_ids: Optional[List[str]] = None,
        visual_cue: str = "",
        unsupported_reason: str = "",
    ) -> None:
        q = _normalize_question(_clean_str(qa.get("question")))
        a = _clean_str(qa.get("answer"))
        if not q.strip() or not a:
            return

        conf = _to_float(qa.get("confidence", coverage), coverage)
        conf = min(conf, coverage)
        if conf < min_qa_conf:
            return

        image_ref = _clean_str(qa.get("image_ref")) or "both"
        evidence = _clean_str(qa.get("evidence"))

        if qa_type == "refusal_vqa" and not _is_standard_unsupported_reason(unsupported_reason):
            return

        key = (
            qa_type,
            q,
            a,
            image_ref,
            tuple(point_ids or []),
            point_id or "",
            unsupported_reason,
        )
        if key in seen_sft:
            return
        seen_sft.add(key)

        item = make_training_item(
            item_id=f"{sid}__{qa_type}__{idx:03d}",
            study_id=sid,
            qa_type=qa_type,
            rel_imgs=rel_imgs,
            modality=modality,
            split=split,
            coverage_confidence=coverage,
            visible_count=visible_count,
            total_count=total_count,
            question=q,
            answer=a,
            confidence=conf,
            image_ref=image_ref,
            evidence=evidence,
            visual_cue=visual_cue,
            point_id=point_id,
            point_ids=point_ids,
            unsupported_reason=unsupported_reason,
        )
        sft_items.append(item)

    if coverage >= float(min_coverage):
        agg = obj.get("aggregated_vqa") or {}
        q = _normalize_question(_clean_str(agg.get("question")))
        a = _clean_str(agg.get("answer"))
        if q.strip() and a:
            agg_item = make_training_item(
                item_id=f"{sid}__aggregated_vqa__000",
                study_id=sid,
                qa_type="aggregated_vqa",
                rel_imgs=rel_imgs,
                modality=modality,
                split=split,
                coverage_confidence=coverage,
                visible_count=visible_count,
                total_count=total_count,
                question=q,
                answer=a,
                confidence=min(_to_float(agg.get("confidence", coverage), coverage), coverage),
                image_ref="both",
                evidence=_clean_str(agg.get("evidence")),
                visual_cue=_clean_str(agg.get("visual_cue")),
            )

    for idx, qa in enumerate(obj.get("point_vqa") or []):
        add_sft_item("point_vqa", idx, qa, point_id=_clean_str(qa.get("point_id")) or None)

    for idx, qa in enumerate(obj.get("coref_vqa") or []):
        add_sft_item("coref_vqa", idx, qa, point_id=_clean_str(qa.get("point_id")) or None)

    for idx, qa in enumerate(obj.get("comparison_vqa") or []):
        point_ids = [str(x).strip() for x in (qa.get("point_ids") or []) if str(x).strip()]
        add_sft_item("comparison_vqa", idx, qa, point_ids=point_ids or None)

    for idx, qa in enumerate(obj.get("refusal_vqa") or []):
        add_sft_item(
            "refusal_vqa",
            idx,
            qa,
            point_id=_clean_str(qa.get("point_id")) or None,
            unsupported_reason=_clean_str(qa.get("unsupported_reason")),
        )

    for idx, pr in enumerate(obj.get("pairwise_preferences") or []):
        chosen = _clean_str(pr.get("chosen"))
        rejected = _clean_str(pr.get("rejected"))
        neg_type = _clean_str(pr.get("neg_type"))
        if not chosen or not rejected or neg_type not in NEGATIVE_TYPES:
            continue
        affected_ids = [str(x).strip() for x in (pr.get("affected_point_ids") or []) if str(x).strip()]
        pref_strength = max(0.0, min(1.0, _to_float(pr.get("preference_strength", 0.5), 0.5)))
        key = (chosen, rejected, neg_type, tuple(affected_ids))
        if key in seen_pref:
            continue
        seen_pref.add(key)
        pref_items.append(
            make_preference_item(
                item_id=f"{sid}__pref__{idx:03d}__{neg_type}",
                study_id=sid,
                rel_imgs=rel_imgs,
                modality=modality,
                split=split,
                coverage_confidence=coverage,
                visible_count=visible_count,
                total_count=total_count,
                prompt=pref_prompt,
                chosen=chosen,
                rejected=rejected,
                neg_type=neg_type,
                affected_point_ids=affected_ids,
                preference_strength=pref_strength,
                difficulty_weight=difficulty_weight,
            )
        )

    return agg_item, sft_items, pref_items, reward_item



def rebuild_exports_from_meta(
    meta_rows: List[Dict[str, Any]],
    min_coverage: float,
    min_qa_conf: float,
    pref_prompt: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    agg_items: List[Dict[str, Any]] = []
    sft_items: List[Dict[str, Any]] = []
    pref_items: List[Dict[str, Any]] = []
    reward_items: List[Dict[str, Any]] = []

    seen_agg_ids = set()
    seen_sft_ids = set()
    seen_pref_ids = set()
    seen_reward_ids = set()

    for row in tqdm(meta_rows, desc="Rebuilding exports", unit="study"):
        sid = _clean_str(row.get("id"))
        rel_imgs = row.get("image") or []
        modality = _clean_str(row.get("source"))
        split = _clean_str(row.get("split")) or "train"
        obj = row.get("result") or {}

        if not sid or not isinstance(obj, dict) or not isinstance(rel_imgs, list) or len(rel_imgs) != 2:
            continue

        agg_item, sft_batch, pref_batch, reward_item = build_export_items(
            sid=sid,
            rel_imgs=rel_imgs,
            modality=modality,
            split=split,
            obj=obj,
            min_coverage=min_coverage,
            min_qa_conf=min_qa_conf,
            pref_prompt=pref_prompt,
        )

        if agg_item is not None and agg_item["id"] not in seen_agg_ids:
            seen_agg_ids.add(agg_item["id"])
            agg_items.append(agg_item)

        for item in sft_batch:
            if item["id"] not in seen_sft_ids:
                seen_sft_ids.add(item["id"])
                sft_items.append(item)

        for item in pref_batch:
            if item["id"] not in seen_pref_ids:
                seen_pref_ids.add(item["id"])
                pref_items.append(item)

        if reward_item["id"] not in seen_reward_ids:
            seen_reward_ids.add(reward_item["id"])
            reward_items.append(reward_item)

    agg_items.sort(key=lambda x: x.get("id", ""))
    sft_items.sort(key=lambda x: x.get("id", ""))
    pref_items.sort(key=lambda x: x.get("id", ""))
    reward_items.sort(key=lambda x: x.get("id", ""))

    return agg_items, sft_items, pref_items, reward_items


# ============================================================
# Worker
# ============================================================


def process_one_sample(
    sample: Dict[str, Any],
    api_key: str,
    base_url: str,
    model: str,
    image_root: str,
    out_meta_fp,
    out_meta_lock: threading.Lock,
    sleep_s: float,
) -> Tuple[str, bool]:
    sid = str(sample.get("id", "")).strip()
    if not sid:
        return "", False

    def _run() -> Dict[str, Any]:
        client = get_client(api_key, base_url)

        modality = str(sample.get("source") or "").strip()
        report_text = get_report_text(sample)
        if not report_text:
            raise ValueError("Missing report_text (first gpt.value in conversations).")

        rel_imgs = sample.get("image")
        if not isinstance(rel_imgs, list) or len(rel_imgs) != 2:
            raise ValueError("Expected exactly 2 images in sample['image'].")

        abs_imgs = resolve_image_paths(image_root, rel_imgs)
        user_text = build_user_prompt(modality=modality, report_text=report_text)

        obj = with_retries(
            lambda: try_chat_json(client, model, user_text, abs_imgs),
            max_tries=5,
            base_sleep=1.0,
        )
        if not isinstance(obj, dict):
            raise ValueError("Model output is not a JSON object.")

        obj = normalize_counts(obj)

        meta_out = {
            "id": sid,
            "image": rel_imgs,
            "source": modality,
            "split": sample.get("split", "train"),
            "result": obj,
        }
        return meta_out

    try:
        meta_out = _run()
        append_jsonl_locked(out_meta_fp, out_meta_lock, meta_out)
        if sleep_s > 0:
            time.sleep(sleep_s)
        return sid, True
    except Exception as e:
        err = {
            "id": sid,
            "error": str(e),
            "image": sample.get("image"),
            "source": sample.get("source"),
        }
        append_jsonl_locked(out_meta_fp, out_meta_lock, err)
        if sleep_s > 0:
            time.sleep(sleep_s)
        return sid, False


# ============================================================
# Main
# ============================================================


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_json", required=True, help="Input JSON / JSONL with llava-style samples")
    ap.add_argument("--image_root", default="", help="Root dir containing images (default: dirname(in_json))")
    ap.add_argument("--out_meta_jsonl", required=True, help="Output meta JSONL (append/resumable)")
    ap.add_argument("--out_agg_json", required=True, help="Output aggregated QA JSON")
    ap.add_argument("--out_sft_json", required=True, help="Output grounded multi-image SFT JSON")
    ap.add_argument("--out_pref_json", required=True, help="Output preference JSON")
    ap.add_argument("--out_reward_json", required=True, help="Output reward JSON")
    ap.add_argument("--base_url", default="https://dashscope.aliyuncs.com/compatible-mode/v1", help="DashScope OpenAI-compatible base URL for CN North 2 (Beijing)")
    ap.add_argument("--model", default="qwen3.6-plus", help="DashScope model name")
    ap.add_argument("--min_coverage", type=float, default=0.5, help="Keep aggregated QA only if coverage_confidence >= min_coverage")
    ap.add_argument("--min_qa_conf", type=float, default=0.3, help="Keep SFT QA only if qa confidence >= min_qa_conf")
    ap.add_argument("--pref_prompt", default="Describe only the findings supported by the provided ultrasound images in concise ultrasound-report style.", help="Prompt used in exported preference data")
    ap.add_argument("--limit", type=int, default=0, help="Process only first N items (0 means all)")
    ap.add_argument("--sleep", type=float, default=0.0, help="Sleep seconds after each sample (per thread)")
    ap.add_argument("--workers", type=int, default=24, help="Number of worker threads")
    args = ap.parse_args()

    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        print("ERROR: Please set env var DASHSCOPE_API_KEY.", file=sys.stderr)
        sys.exit(2)

    data = load_json_or_jsonl(args.in_json)
    if not isinstance(data, list):
        raise ValueError("Input must be a JSON list or JSONL.")

    in_dir = os.path.dirname(os.path.abspath(args.in_json))
    image_root = args.image_root.strip() or in_dir

    done_ids = read_jsonl_done_ids_success_only(args.out_meta_jsonl, id_field="id")
    it = data[:args.limit] if args.limit and args.limit > 0 else data
    todo = [
        s for s in it
        if str(s.get("id", "")).strip() and str(s.get("id", "")).strip() not in done_ids
    ]

    Path(args.out_meta_jsonl).parent.mkdir(parents=True, exist_ok=True)
    out_meta_lock = threading.Lock()

    if todo:
        with open(args.out_meta_jsonl, "a", encoding="utf-8") as out_meta_fp:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futures = [
                    ex.submit(
                        process_one_sample,
                        sample,
                        api_key,
                        args.base_url,
                        args.model,
                        image_root,
                        out_meta_fp,
                        out_meta_lock,
                        args.sleep,
                    )
                    for sample in todo
                ]

                pbar = tqdm(total=len(futures), desc=f"Distilling (workers={args.workers})", unit="study")
                success_count = 0
                fail_count = 0
                for fut in as_completed(futures):
                    _, success = fut.result()
                    if success:
                        success_count += 1
                    else:
                        fail_count += 1
                    pbar.update(1)
                pbar.close()

        print(f"Distillation finished. success={success_count} fail={fail_count}")
    else:
        print("No new studies to process. Rebuilding exports from existing meta JSONL...")

    meta_rows = load_success_meta_rows(args.out_meta_jsonl, id_field="id")
    agg_items, sft_items, pref_items, reward_items = rebuild_exports_from_meta(
        meta_rows=meta_rows,
        min_coverage=args.min_coverage,
        min_qa_conf=args.min_qa_conf,
        pref_prompt=args.pref_prompt,
    )

    save_json(args.out_agg_json, agg_items)
    save_json(args.out_sft_json, sft_items)
    save_json(args.out_pref_json, pref_items)
    save_json(args.out_reward_json, reward_items)

    print(
        f"Done."
        f"meta_jsonl={args.out_meta_jsonl}"
        f"agg_json={args.out_agg_json} items={len(agg_items)}"
        f"sft_json={args.out_sft_json} items={len(sft_items)}"
        f"pref_json={args.out_pref_json} items={len(pref_items)}"
        f"reward_json={args.out_reward_json} items={len(reward_items)}"
    )


if __name__ == "__main__":
    main()
