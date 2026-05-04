#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Test-only distillation pipeline for 2-image ultrasound report-template data.

Goal:
Build a CLEAN evaluation-oriented meta JSONL and then export two test sets:
1) VQA-style test set
2) Grounded report-style test set

Core design principles:
- Keep only a small number of high-value outputs for evaluation.
- Use claim-level visibility as the primary gold standard.
- Derive two natural-language references from the same structured gold standard:
  (a) test_vqa
  (b) grounded_report
- Preserve structured evaluation fields so downstream LLM-as-judge or rule-based
  evaluation can rely on visible lesion points / key findings / forbidden claims.

Expected input sample format:
{
  "id": "...",
  "image": ["rel/path1.jpg", "rel/path2.jpg"],
  "conversations": [
    {"from": "human", "value": "..."},
    {"from": "gpt", "value": "report text here"}
  ],
  "source": "...",   # optional
  "split": "test"    # optional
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

SYSTEM_PROMPT = """You are an assistant for TEST-ONLY ultrasound report grounding distillation.

You will be given:
- exactly two ultrasound images
- one report text from the same study

Your task is NOT to generate training-style multi-branch supervision.
Your task is to build a CLEAN, EVALUATION-ORIENTED gold standard package.

Core objective:
1) Identify which report points are truly supported by the provided images.
2) Separate visible abnormal / lesion-like findings from visible normal findings.
3) Produce exactly two natural-language gold references derived from the same structured standard:
   - one VQA-style answer
   - one grounded report-style statement
4) Preserve structured fields for later evaluation, especially:
   - visible lesion points
   - key findings
   - optional findings
   - forbidden claims

Hard rules:
1) Report faithfulness is mandatory.
   - Do NOT introduce findings, organs, diagnoses, severity, measurements, recommendations,
     or implications that are not explicitly present in the report.

2) Strict visual grounding is mandatory.
   - A point can be marked visible only if it is reasonably supported by the two provided images.
   - If a statement requires Doppler/CDFI, spectral mode, measurement calipers, wider sweep,
     dynamic cine, additional scan planes, or non-image clinical context, mark it not visible.

3) Testing gold should be conservative.
   - When uncertain, prefer not_visible over visible.
   - Do NOT include shaky claims in visible_lesion_points.

4) Output must be valid JSON only.
   - No markdown. No explanation. No extra text.

5) visual_cue must remain objective and visual.
   - Allowed: echogenicity, contour, shape, boundary, lumen, wall, internal echoes,
     posterior features, visible vessels/ducts if truly seen, relative brightness.
   - Forbidden: suggests, likely, consistent with, possible, diagnosis words unless they literally
     appear in the report point.

6) Language requirements:
   - test_vqa and grounded_report must be in English.
   - structured fields may contain English claim text.
   - Keep language concise and objective.

7) Evaluation fields:
   - visible_points_all: all visible points
   - visible_lesion_points: visible abnormal or lesion-like findings only
   - not_visible_points: unsupported points
   - key_findings: must-hit findings for evaluation (usually visible abnormal / high-value points)
   - optional_findings: visible but lower-priority findings
   - forbidden_claims: claims that should NOT be asserted from these two images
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

Task Part B. Build evaluation-oriented structured gold fields.
4) Generate visible_points_all.
   - Include all visible points.
   - Each item should include id and point.

5) Generate visible_lesion_points.
   - Include only visible abnormal / lesion-like / clinically salient abnormal findings.
   - Exclude ordinary normal template findings.
   - If there are no clear visible abnormal findings, return an empty list.

6) Generate not_visible_points.
   - Include all points that are unsupported by the current two images.
   - Each item should include id and point.

7) Generate key_findings.
   - These are must-hit findings for evaluation.
   - Prefer visible abnormal findings or the most clinically important visible findings.
   - Keep this list small and strict.

8) Generate optional_findings.
   - Visible findings that may be mentioned but are not strictly required.
   - Usually visible normal or lower-priority findings.

9) Generate forbidden_claims.
   - These are claims that should not be asserted from the current two images.
   - Usually derived from not_visible_points.
   - Each item should include id and point.

Task Part C. Generate two natural-language gold references.
10) Generate test_vqa.
   - Exactly one VQA-style QA pair.
   - Question must be fixed-style and include exactly:
     "\\n<image>\\n<image>"
   - The answer must summarize only visible supported findings.
   - No diagnosis overreach.
   - No template overcompletion.
   - English only.

11) Generate grounded_report.
   - Exactly one concise ultrasound findings statement.
   - NOT in Q/A form.
   - Must sound like a short findings section.
   - Must only contain visible supported findings.
   - Must not over-complete into a full template.
   - English only.

Recommended VQA question format:
"Based on the provided ultrasound images, what visible findings can be confirmed?\\n<image>\\n<image>"

Recommended grounded_report style:
- concise
- report-like
- image-grounded
- no unsupported normal template completion
- no diagnosis overreach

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
  "visible_points_all": [
    {{"id": "P1", "point": "..."}}
  ],
  "visible_lesion_points": [
    {{"id": "P2", "point": "..."}}
  ],
  "not_visible_points": [
    {{"id": "P3", "point": "..."}}
  ],
  "key_findings": [
    {{"id": "P2", "point": "..."}}
  ],
  "optional_findings": [
    {{"id": "P1", "point": "..."}}
  ],
  "forbidden_claims": [
    {{"id": "P3", "point": "..."}}
  ],
  "test_vqa": {{
    "question": "Based on the provided ultrasound images, what visible findings can be confirmed?\\n<image>\\n<image>",
    "answer": "...",
    "evidence": "...",
    "confidence": 0.0
  }},
  "grounded_report": {{
    "text": "...",
    "evidence": "...",
    "confidence": 0.0
  }}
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



def _normalize_point_list(arr: Any) -> List[Dict[str, str]]:
    if not isinstance(arr, list):
        return []
    out: List[Dict[str, str]] = []
    for x in arr:
        if not isinstance(x, dict):
            continue
        pid = _clean_str(x.get("id"))
        point = _clean_str(x.get("point"))
        if pid and point:
            out.append({"id": pid, "point": point})
    return out



def normalize_counts(obj: Dict[str, Any]) -> Dict[str, Any]:
    jud = obj.get("visibility_judgement") or []
    total = len(jud)
    visible = sum(1 for x in jud if isinstance(x, dict) and bool(x.get("visible")))
    obj["total_count"] = int(total)
    obj["visible_count"] = int(visible)
    obj["coverage_confidence"] = round(visible / total, 3) if total > 0 else 0.0
    cap = float(obj["coverage_confidence"])

    # report_points
    rpt = obj.get("report_points") or []
    clean_rpt = []
    for p in rpt:
        if not isinstance(p, dict):
            continue
        pid = _clean_str(p.get("id"))
        point = _clean_str(p.get("point"))
        if pid and point:
            clean_rpt.append({"id": pid, "point": point})
    obj["report_points"] = clean_rpt
    point_map = {x["id"]: x["point"] for x in clean_rpt}

    # visibility_judgement
    clean_jud = []
    if isinstance(jud, list):
        for x in jud:
            if not isinstance(x, dict):
                continue
            pid = _clean_str(x.get("id"))
            if not pid:
                continue
            clean_jud.append(
                {
                    "id": pid,
                    "visible": bool(x.get("visible")),
                    "image_ref": _clean_str(x.get("image_ref")) or ("both" if bool(x.get("visible")) else "none"),
                    "visual_cue": _clean_str(x.get("visual_cue")),
                    "reason_if_not_visible": _clean_str(x.get("reason_if_not_visible")),
                    "evidence": _clean_str(x.get("evidence")),
                }
            )
    obj["visibility_judgement"] = clean_jud

    # structured eval lists
    for key in [
        "visible_points_all",
        "visible_lesion_points",
        "not_visible_points",
        "key_findings",
        "optional_findings",
        "forbidden_claims",
    ]:
        obj[key] = _normalize_point_list(obj.get(key))

    # Fallbacks from visibility if model omitted fields
    if not obj["visible_points_all"]:
        obj["visible_points_all"] = [
            {"id": x["id"], "point": point_map.get(x["id"], "")}
            for x in clean_jud if x["visible"] and point_map.get(x["id"], "")
        ]
    if not obj["not_visible_points"]:
        obj["not_visible_points"] = [
            {"id": x["id"], "point": point_map.get(x["id"], "")}
            for x in clean_jud if not x["visible"] and point_map.get(x["id"], "")
        ]
    if not obj["forbidden_claims"]:
        obj["forbidden_claims"] = list(obj["not_visible_points"])

    # test_vqa
    if isinstance(obj.get("test_vqa"), dict):
        vqa = obj["test_vqa"]
        vqa["question"] = _normalize_question(vqa.get("question", "Based on the provided ultrasound images, what visible findings can be confirmed?"))
        vqa["answer"] = _clean_str(vqa.get("answer"))
        vqa["evidence"] = _clean_str(vqa.get("evidence"))
        vqa["confidence"] = min(_to_float(vqa.get("confidence", cap), cap), cap)
    else:
        obj["test_vqa"] = {
            "question": _normalize_question("Based on the provided ultrasound images, what visible findings can be confirmed?"),
            "answer": "",
            "evidence": "",
            "confidence": cap,
        }

    # grounded_report
    if isinstance(obj.get("grounded_report"), dict):
        gr = obj["grounded_report"]
        gr["text"] = _clean_str(gr.get("text"))
        gr["evidence"] = _clean_str(gr.get("evidence"))
        gr["confidence"] = min(_to_float(gr.get("confidence", cap), cap), cap)
    else:
        obj["grounded_report"] = {"text": "", "evidence": "", "confidence": cap}

    return obj


# ============================================================
# OpenAI / DashScope compatible API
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


def make_test_vqa_item(
    *,
    study_id: str,
    rel_imgs: List[str],
    modality: str,
    split: str,
    obj: Dict[str, Any],
) -> Dict[str, Any]:
    vqa = obj.get("test_vqa", {}) or {}
    return {
        "id": f"{study_id}__test_vqa",
        "study_id": study_id,
        "image": rel_imgs,
        "source": modality,
        "split": split or "test",
        "coverage_confidence": _to_float(obj.get("coverage_confidence", 0.0), 0.0),
        "visible_count": int(obj.get("visible_count", 0) or 0),
        "total_count": int(obj.get("total_count", 0) or 0),
        "visible_lesion_points": obj.get("visible_lesion_points", []),
        "key_findings": obj.get("key_findings", []),
        "optional_findings": obj.get("optional_findings", []),
        "forbidden_claims": obj.get("forbidden_claims", []),
        "conversations": [
            {"from": "human", "value": _normalize_question(vqa.get("question", "Based on the provided ultrasound images, what visible findings can be confirmed?"))},
            {"from": "gpt", "value": _clean_str(vqa.get("answer"))},
        ],
        "evidence": _clean_str(vqa.get("evidence")),
        "confidence": min(_to_float(vqa.get("confidence", 0.0), 0.0), _to_float(obj.get("coverage_confidence", 0.0), 0.0)),
    }



def make_grounded_report_item(
    *,
    study_id: str,
    rel_imgs: List[str],
    modality: str,
    split: str,
    obj: Dict[str, Any],
    report_prompt: str,
) -> Dict[str, Any]:
    gr = obj.get("grounded_report", {}) or {}
    prompt = _normalize_question(report_prompt)
    return {
        "id": f"{study_id}__grounded_report",
        "study_id": study_id,
        "image": rel_imgs,
        "source": modality,
        "split": split or "test",
        "coverage_confidence": _to_float(obj.get("coverage_confidence", 0.0), 0.0),
        "visible_count": int(obj.get("visible_count", 0) or 0),
        "total_count": int(obj.get("total_count", 0) or 0),
        "visible_lesion_points": obj.get("visible_lesion_points", []),
        "key_findings": obj.get("key_findings", []),
        "optional_findings": obj.get("optional_findings", []),
        "forbidden_claims": obj.get("forbidden_claims", []),
        "conversations": [
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": _clean_str(gr.get("text"))},
        ],
        "evidence": _clean_str(gr.get("evidence")),
        "confidence": min(_to_float(gr.get("confidence", 0.0), 0.0), _to_float(obj.get("coverage_confidence", 0.0), 0.0)),
    }



def rebuild_exports_from_meta(
    meta_rows: List[Dict[str, Any]],
    report_prompt: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    test_vqa_items: List[Dict[str, Any]] = []
    grounded_report_items: List[Dict[str, Any]] = []

    seen_vqa = set()
    seen_report = set()

    for row in tqdm(meta_rows, desc="Rebuilding test exports", unit="study"):
        sid = _clean_str(row.get("id"))
        rel_imgs = row.get("image") or []
        modality = _clean_str(row.get("source"))
        split = _clean_str(row.get("split")) or "test"
        obj = row.get("result") or {}

        if not sid or not isinstance(obj, dict) or not isinstance(rel_imgs, list) or len(rel_imgs) != 2:
            continue

        vqa_item = make_test_vqa_item(
            study_id=sid,
            rel_imgs=rel_imgs,
            modality=modality,
            split=split,
            obj=obj,
        )
        report_item = make_grounded_report_item(
            study_id=sid,
            rel_imgs=rel_imgs,
            modality=modality,
            split=split,
            obj=obj,
            report_prompt=report_prompt,
        )

        if vqa_item["id"] not in seen_vqa:
            seen_vqa.add(vqa_item["id"])
            test_vqa_items.append(vqa_item)

        if report_item["id"] not in seen_report:
            seen_report.add(report_item["id"])
            grounded_report_items.append(report_item)

    test_vqa_items.sort(key=lambda x: x.get("id", ""))
    grounded_report_items.sort(key=lambda x: x.get("id", ""))

    return test_vqa_items, grounded_report_items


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
            "split": sample.get("split", "test"),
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
    ap.add_argument("--in_json", required=True, help="Input JSON / JSONL with 2-image ultrasound test samples")
    ap.add_argument("--image_root", default="", help="Root dir containing images (default: dirname(in_json))")
    ap.add_argument("--out_meta_jsonl", required=True, help="Output meta JSONL (append/resumable)")
    ap.add_argument("--out_test_vqa_json", required=True, help="Output test VQA JSON")
    ap.add_argument("--out_grounded_report_json", required=True, help="Output grounded report JSON")
    ap.add_argument("--base_url", default="https://dashscope.aliyuncs.com/compatible-mode/v1", help="DashScope OpenAI-compatible base URL for CN North 2 (Beijing)")
    ap.add_argument("--model", default="qwen3.6-plus", help="DashScope model name")
    ap.add_argument("--report_prompt", default="Please write a concise ultrasound findings statement using only the findings supported by the provided images.", help="Prompt used in exported grounded-report test data")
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

                pbar = tqdm(total=len(futures), desc=f"Distilling TEST meta (workers={args.workers})", unit="study")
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

        print(f"Test distillation finished. success={success_count} fail={fail_count}")
    else:
        print("No new studies to process. Rebuilding test exports from existing meta JSONL...")

    meta_rows = load_success_meta_rows(args.out_meta_jsonl, id_field="id")
    test_vqa_items, grounded_report_items = rebuild_exports_from_meta(
        meta_rows=meta_rows,
        report_prompt=args.report_prompt,
    )

    save_json(args.out_test_vqa_json, test_vqa_items)
    save_json(args.out_grounded_report_json, grounded_report_items)

    print(
        f"Done.\n"
        f"meta_jsonl={args.out_meta_jsonl}\n"
        f"test_vqa_json={args.out_test_vqa_json} items={len(test_vqa_items)}\n"
        f"grounded_report_json={args.out_grounded_report_json} items={len(grounded_report_items)}"
    )


if __name__ == "__main__":
    main()
