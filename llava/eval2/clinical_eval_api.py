#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Clinical error-oriented evaluator for ultrasound grounded report generation.

Adapted from the user's existing OpenAI-compatible pipeline skeleton:
- keeps the same image -> data URL helper
- retains rate limiting / concurrency / retry logic
- uses one API call per prediction case

Primary clinical dimensions:
1) Missed diagnosis        (漏诊)
2) Misdiagnosis            (错诊)
3) Overdiagnosis / extra   (多余诊断)

Input A: prediction JSON / JSONL
Expected per-row format (example):
{
  "id": "liver_215731__grounded_report",
  "study_id": "liver_215731",
  "prompt": "Please write ...",
  "prediction": "...",
  "reference": "...",                     # optional
  "source": "liver",                      # optional
  "split": "test",                        # optional
  "image_paths": ["US_image/...", ...],   # optional
  "resolved_paths": ["/abs/a.jpg", ...]   # optional
}

Input B: trusted template JSON / JSONL
Expected per-row format (example):
{
  "id": "liver_215731",
  "image": ["US_image/...", "US_image/..."],
  "source": "liver",
  "split": "test",
  "result": {
    "visible_points_all": [...],
    "key_findings": [...],
    "optional_findings": [...],
    "forbidden_claims": [...],
    "coverage_confidence": 0.3,
    "visibility_judgement": [...],
    ...
  }
}

Main outputs:
- per-case eval JSONL
- per-case eval JSON
- dataset summary JSON
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import random
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict, deque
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

            if id_field in obj and isinstance(obj.get("scores"), dict):
                done.add(str(obj[id_field]))
    return done



def load_success_rows(path: str, id_field: str = "id") -> List[Dict[str, Any]]:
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
            if sid and isinstance(obj.get("scores"), dict):
                rows_by_id[sid] = obj
    return [rows_by_id[k] for k in sorted(rows_by_id.keys())]


# ============================================================
# String / numeric helpers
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



def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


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


SYSTEM_PROMPT = """You are a senior ultrasound quality evaluator.

Your task is to judge a model-generated findings statement using a TRUSTED point-level template.
The primary goal is clinical error-oriented evaluation, not textual similarity.

You must evaluate along three dimensions:
1) missed diagnosis: clinically relevant visible findings that should have been mentioned but were omitted
2) misdiagnosis: a finding was mentioned but described incorrectly relative to the trusted visible finding
3) overdiagnosis: unsupported or non-visible findings were added beyond what the trusted template supports

Important distinctions:
- wrong/misdiagnosis = the prediction talks about a relevant visible target but gets the fact wrong
  Examples: polarity flip, side flip, location swap, count mismatch, severity mismatch, attribute mismatch.
- extra/overdiagnosis = the prediction adds content that is not supported by visible findings at all
  Examples: mentions another organ, adds a normal-template sentence, adds a diagnosis not grounded in the visible points.

Evaluation policy:
- The trusted template is the primary ground truth.
- The reference text is only auxiliary context and should NOT override the trusted template.
- Prefer conservative judgement. Do not hallucinate hidden support.
- Ignore pure stylistic text such as 'In the provided images' if it adds no clinical content.
- Output JSON only.
"""


JUDGE_PROMPT_TEMPLATE = """Input case:
{case_payload}

Your tasks:

Task 1. Build gold clinical diagnostic units from the trusted template.
- Use visible_points_all as the gold visible set.
- key_findings are high-priority units.
- optional_findings are low-priority units.
- forbidden_claims are unsupported units that should not be asserted from these images.
- Keep each gold unit atomic.

Task 2. Extract prediction clinical diagnostic units.
- Split the prediction into atomic clinical units.
- Ignore pure stylistic/non-clinical phrases.
- For each prediction unit, keep concise wording.

Task 3. For each prediction unit, assign one label:
- supported
- partially_supported
- wrong
- extra
- style_only

Rules:
- supported: clearly grounded in visible gold points.
- partially_supported: overlaps with a visible gold point but is incomplete, merged, or slightly over-extended.
- wrong: addresses a visible target but states an incorrect fact.
- extra: unsupported by visible gold points, usually forbidden, template-overcompleted, or overreaching.
- style_only: no clinical content.

For wrong units, choose error_subtype from:
- polarity_flip
- severity_flip
- attribute_value_mismatch
- organ_swap
- location_or_side_swap
- count_mismatch
- extent_mismatch
- other_wrong

For extra units, choose error_subtype from:
- unsupported_other_organ
- template_overcompletion
- unsupported_comparison
- unsupported_normal_statement
- diagnostic_overreach
- unsupported_detail
- other_extra

Task 4. For each gold visible unit, assess whether it is:
- matched
- partially_matched
- missed

Task 5. Provide a short clinical summary.

Return STRICT JSON with this schema:
{
  "gold_units": [
    {
      "unit_id": "G1",
      "source_point_id": "P1",
      "text": "...",
      "priority": "key|visible|optional"
    }
  ],
  "prediction_units": [
    {
      "unit_id": "U1",
      "text": "...",
      "label": "supported|partially_supported|wrong|extra|style_only",
      "matched_gold_unit_ids": ["G1"],
      "matched_point_ids": ["P1"],
      "related_forbidden_ids": ["P8"],
      "error_subtype": "",
      "rationale": "..."
    }
  ],
  "gold_unit_assessment": [
    {
      "unit_id": "G1",
      "source_point_id": "P1",
      "status": "matched|partially_matched|missed",
      "matched_prediction_unit_ids": ["U1"],
      "rationale": "..."
    }
  ],
  "clinical_summary": {
    "miss_comment": "...",
    "misdiagnosis_comment": "...",
    "overdiagnosis_comment": "...",
    "overall_comment": "..."
  }
}

Return JSON only.
"""



def try_chat_json(client: OpenAI, model: str, prompt_text: str, abs_imgs: Optional[List[str]] = None) -> Dict[str, Any]:
    content: List[Dict[str, Any]] = []
    abs_imgs = abs_imgs or []
    for p in abs_imgs:
        content.append({"type": "image_url", "image_url": {"url": image_to_data_url(p)}})
    content.append({"type": "text", "text": prompt_text})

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
# Clinical scoring
# ============================================================

GOLD_PRIORITY_WEIGHT = {
    "key": 3.0,
    "visible": 2.0,
    "optional": 1.0,
}

WRONG_SUBTYPE_WEIGHT = {
    "polarity_flip": 3.0,
    "severity_flip": 2.0,
    "attribute_value_mismatch": 2.0,
    "organ_swap": 3.0,
    "location_or_side_swap": 3.0,
    "count_mismatch": 2.0,
    "extent_mismatch": 2.0,
    "other_wrong": 2.0,
}

EXTRA_SUBTYPE_WEIGHT = {
    "unsupported_other_organ": 2.0,
    "template_overcompletion": 2.0,
    "unsupported_comparison": 2.0,
    "unsupported_normal_statement": 2.0,
    "diagnostic_overreach": 3.0,
    "unsupported_detail": 1.0,
    "other_extra": 1.0,
}



def _priority_weight(priority: str) -> float:
    return GOLD_PRIORITY_WEIGHT.get(_clean_str(priority), 2.0)



def _wrong_weight(subtype: str) -> float:
    return WRONG_SUBTYPE_WEIGHT.get(_clean_str(subtype), 2.0)



def _extra_weight(subtype: str) -> float:
    return EXTRA_SUBTYPE_WEIGHT.get(_clean_str(subtype), 1.0)



def normalize_eval_obj(obj: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        "gold_units": [],
        "prediction_units": [],
        "gold_unit_assessment": [],
        "clinical_summary": {
            "miss_comment": "",
            "misdiagnosis_comment": "",
            "overdiagnosis_comment": "",
            "overall_comment": "",
        },
    }

    gold_units = obj.get("gold_units") or []
    for i, x in enumerate(gold_units, 1):
        if not isinstance(x, dict):
            continue
        out["gold_units"].append(
            {
                "unit_id": _clean_str(x.get("unit_id")) or f"G{i}",
                "source_point_id": _clean_str(x.get("source_point_id")),
                "text": _clean_str(x.get("text")),
                "priority": _clean_str(x.get("priority")) or "visible",
            }
        )

    pred_units = obj.get("prediction_units") or []
    for i, x in enumerate(pred_units, 1):
        if not isinstance(x, dict):
            continue
        label = _clean_str(x.get("label")) or "style_only"
        if label not in {"supported", "partially_supported", "wrong", "extra", "style_only"}:
            label = "style_only"
        out["prediction_units"].append(
            {
                "unit_id": _clean_str(x.get("unit_id")) or f"U{i}",
                "text": _clean_str(x.get("text")),
                "label": label,
                "matched_gold_unit_ids": [str(y).strip() for y in (x.get("matched_gold_unit_ids") or []) if str(y).strip()],
                "matched_point_ids": [str(y).strip() for y in (x.get("matched_point_ids") or []) if str(y).strip()],
                "related_forbidden_ids": [str(y).strip() for y in (x.get("related_forbidden_ids") or []) if str(y).strip()],
                "error_subtype": _clean_str(x.get("error_subtype")),
                "rationale": _clean_str(x.get("rationale")),
            }
        )

    gold_ass = obj.get("gold_unit_assessment") or []
    for x in gold_ass:
        if not isinstance(x, dict):
            continue
        status = _clean_str(x.get("status")) or "missed"
        if status not in {"matched", "partially_matched", "missed"}:
            status = "missed"
        out["gold_unit_assessment"].append(
            {
                "unit_id": _clean_str(x.get("unit_id")),
                "source_point_id": _clean_str(x.get("source_point_id")),
                "status": status,
                "matched_prediction_unit_ids": [str(y).strip() for y in (x.get("matched_prediction_unit_ids") or []) if str(y).strip()],
                "rationale": _clean_str(x.get("rationale")),
            }
        )

    cs = obj.get("clinical_summary") or {}
    if isinstance(cs, dict):
        out["clinical_summary"] = {
            "miss_comment": _clean_str(cs.get("miss_comment")),
            "misdiagnosis_comment": _clean_str(cs.get("misdiagnosis_comment")),
            "overdiagnosis_comment": _clean_str(cs.get("overdiagnosis_comment")),
            "overall_comment": _clean_str(cs.get("overall_comment")),
        }

    return out



def compute_scores(eval_obj: Dict[str, Any]) -> Dict[str, Any]:
    gold_units = eval_obj.get("gold_units") or []
    gold_ass = eval_obj.get("gold_unit_assessment") or []
    pred_units = eval_obj.get("prediction_units") or []

    gold_map = {g["unit_id"]: g for g in gold_units if g.get("unit_id")}
    gold_ass_map = {a["unit_id"]: a for a in gold_ass if a.get("unit_id")}

    total_gold_weight = 0.0
    miss_penalty_weight = 0.0
    missed_units: List[str] = []
    partially_missed_units: List[str] = []
    matched_units: List[str] = []

    for gid, g in gold_map.items():
        w = _priority_weight(g.get("priority", "visible"))
        total_gold_weight += w
        status = _clean_str(gold_ass_map.get(gid, {}).get("status")) or "missed"
        if status == "matched":
            matched_units.append(gid)
        elif status == "partially_matched":
            partially_missed_units.append(gid)
            miss_penalty_weight += 0.5 * w
        else:
            missed_units.append(gid)
            miss_penalty_weight += w

    miss_penalty = miss_penalty_weight / total_gold_weight if total_gold_weight > 0 else 0.0
    miss_score = 100.0 * (1.0 - clamp(miss_penalty, 0.0, 1.0))

    meaningful_pred = [p for p in pred_units if _clean_str(p.get("label")) != "style_only" and _clean_str(p.get("text"))]
    denom_pred = max(len(meaningful_pred), 1)

    wrong_units = [p for p in meaningful_pred if _clean_str(p.get("label")) == "wrong"]
    wrong_penalty_sum = sum(_wrong_weight(p.get("error_subtype", "other_wrong")) / 3.0 for p in wrong_units)
    misdiag_penalty = wrong_penalty_sum / denom_pred
    misdiagnosis_score = 100.0 * (1.0 - clamp(misdiag_penalty, 0.0, 1.0))

    extra_units = [p for p in meaningful_pred if _clean_str(p.get("label")) == "extra"]
    extra_penalty_sum = sum(_extra_weight(p.get("error_subtype", "other_extra")) / 3.0 for p in extra_units)
    overdiag_penalty = extra_penalty_sum / denom_pred
    overdiagnosis_score = 100.0 * (1.0 - clamp(overdiag_penalty, 0.0, 1.0))

    supported_units = [p for p in meaningful_pred if _clean_str(p.get("label")) == "supported"]
    partial_units = [p for p in meaningful_pred if _clean_str(p.get("label")) == "partially_supported"]

    clinical_diagnostic_score = (
        0.40 * miss_score +
        0.35 * misdiagnosis_score +
        0.25 * overdiagnosis_score
    )

    return {
        "miss_score": round(miss_score, 2),
        "misdiagnosis_score": round(misdiagnosis_score, 2),
        "overdiagnosis_score": round(overdiagnosis_score, 2),
        "clinical_diagnostic_score": round(clinical_diagnostic_score, 2),
        "support_stats": {
            "total_meaningful_prediction_units": len(meaningful_pred),
            "supported_units": len(supported_units),
            "partially_supported_units": len(partial_units),
            "wrong_units": len(wrong_units),
            "extra_units": len(extra_units),
        },
        "gold_stats": {
            "total_gold_units": len(gold_units),
            "matched_gold_units": len(matched_units),
            "partially_matched_gold_units": len(partially_missed_units),
            "missed_gold_units": len(missed_units),
        },
        "error_summary": {
            "missed_gold_unit_ids": missed_units,
            "partially_missed_gold_unit_ids": partially_missed_units,
            "wrong_prediction_unit_ids": [p.get("unit_id") for p in wrong_units],
            "extra_prediction_unit_ids": [p.get("unit_id") for p in extra_units],
        },
    }


# ============================================================
# Dataset / join helpers
# ============================================================


def build_template_index(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    idx: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        rid = _clean_str(row.get("id"))
        sid = _clean_str(row.get("study_id"))
        for key in [rid, sid]:
            if key:
                idx[key] = row
    return idx



def choose_rel_or_abs_images(pred: Dict[str, Any], tpl: Dict[str, Any], image_root: str) -> List[str]:
    resolved = pred.get("resolved_paths") or []
    if isinstance(resolved, list) and len(resolved) == 2 and all(os.path.exists(str(x)) for x in resolved):
        return [str(x) for x in resolved]

    rels = pred.get("image_paths") or pred.get("image") or tpl.get("image") or []
    if not isinstance(rels, list) or len(rels) != 2:
        return []

    abs_paths: List[str] = []
    for p in rels:
        p = str(p).replace("\\", "/")
        absp = os.path.join(image_root, p)
        if not os.path.exists(absp):
            return []
        abs_paths.append(absp)
    return abs_paths



def make_case_payload(pred: Dict[str, Any], tpl: Dict[str, Any]) -> Dict[str, Any]:
    result = tpl.get("result") or {}
    visible_points_all = result.get("visible_points_all") or []
    key_findings = result.get("key_findings") or []
    optional_findings = result.get("optional_findings") or []
    forbidden_claims = result.get("forbidden_claims") or []

    return {
        "case_id": _clean_str(pred.get("id")),
        "study_id": _clean_str(pred.get("study_id")) or _clean_str(tpl.get("id")),
        "task": _clean_str(pred.get("qa_type")) or "grounded_report",
        "source": _clean_str(pred.get("source")) or _clean_str(tpl.get("source")),
        "split": _clean_str(pred.get("split")) or _clean_str(tpl.get("split")) or "test",
        "prompt": _clean_str(pred.get("prompt")),
        "prediction": _clean_str(pred.get("prediction")),
        "reference": _clean_str(pred.get("reference")),
        "trusted_template": {
            "coverage_confidence": _to_float(result.get("coverage_confidence", 0.0), 0.0),
            "visible_count": int(result.get("visible_count", 0) or 0),
            "total_count": int(result.get("total_count", 0) or 0),
            "visible_points_all": visible_points_all,
            "key_findings": key_findings,
            "optional_findings": optional_findings,
            "forbidden_claims": forbidden_claims,
        },
    }


# ============================================================
# Worker
# ============================================================


def process_one_case(
    pred: Dict[str, Any],
    tpl: Dict[str, Any],
    api_key: str,
    base_url: str,
    model: str,
    image_root: str,
    send_images: bool,
    out_fp,
    out_lock: threading.Lock,
    sleep_s: float,
) -> Tuple[str, bool]:
    case_id = _clean_str(pred.get("id"))
    if not case_id:
        return "", False

    def _run() -> Dict[str, Any]:
        client = get_client(api_key, base_url)
        abs_imgs = choose_rel_or_abs_images(pred, tpl, image_root) if send_images else []

        case_payload = make_case_payload(pred, tpl)
        prompt_text = JUDGE_PROMPT_TEMPLATE.replace(
            "{case_payload}",
            json.dumps(case_payload, ensure_ascii=False, indent=2)
        )

        obj = with_retries(
            lambda: try_chat_json(client, model, prompt_text, abs_imgs),
            max_tries=5,
            base_sleep=1.0,
        )
        if not isinstance(obj, dict):
            raise ValueError("Model output is not a JSON object.")

        eval_obj = normalize_eval_obj(obj)
        scores = compute_scores(eval_obj)

        result = {
            "id": case_id,
            "study_id": _clean_str(pred.get("study_id")) or _clean_str(tpl.get("id")),
            "source": _clean_str(pred.get("source")) or _clean_str(tpl.get("source")),
            "split": _clean_str(pred.get("split")) or _clean_str(tpl.get("split")) or "test",
            "qa_type": _clean_str(pred.get("qa_type")) or "grounded_report",
            "coverage_confidence": _to_float((tpl.get("result") or {}).get("coverage_confidence", 0.0), 0.0),
            "prompt": _clean_str(pred.get("prompt")),
            "prediction": _clean_str(pred.get("prediction")),
            "reference": _clean_str(pred.get("reference")),
            "judge": eval_obj,
            "scores": scores,
        }
        return result

    try:
        result = _run()
        append_jsonl_locked(out_fp, out_lock, result)
        if sleep_s > 0:
            time.sleep(sleep_s)
        return case_id, True
    except Exception as e:
        err = {
            "id": case_id,
            "study_id": _clean_str(pred.get("study_id")) or _clean_str(tpl.get("id")),
            "source": _clean_str(pred.get("source")) or _clean_str(tpl.get("source")),
            "error": str(e),
        }
        append_jsonl_locked(out_fp, out_lock, err)
        if sleep_s > 0:
            time.sleep(sleep_s)
        return case_id, False


# ============================================================
# Summary
# ============================================================


def mean_or_zero(xs: List[float]) -> float:
    return round(float(statistics.mean(xs)), 4) if xs else 0.0



def summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    metrics = [
        "miss_score",
        "misdiagnosis_score",
        "overdiagnosis_score",
        "clinical_diagnostic_score",
    ]

    summary: Dict[str, Any] = {
        "n_cases": len(rows),
        "macro": {},
        "counts": {
            "wrong_prediction_units": 0,
            "extra_prediction_units": 0,
            "missed_gold_units": 0,
            "partially_missed_gold_units": 0,
        },
        "by_source": {},
        "by_qa_type": {},
        "by_split": {},
    }

    for m in metrics:
        summary["macro"][m] = mean_or_zero([_to_float(r.get("scores", {}).get(m), 0.0) for r in rows])

    total_wrong = 0
    total_extra = 0
    total_missed = 0
    total_partially_missed = 0
    wrong_subtypes = Counter()
    extra_subtypes = Counter()

    for r in rows:
        judge = r.get("judge") or {}
        score_info = r.get("scores") or {}
        total_missed += len(score_info.get("error_summary", {}).get("missed_gold_unit_ids", []) or [])
        total_partially_missed += len(score_info.get("error_summary", {}).get("partially_missed_gold_unit_ids", []) or [])
        for pu in judge.get("prediction_units") or []:
            label = _clean_str(pu.get("label"))
            subtype = _clean_str(pu.get("error_subtype"))
            if label == "wrong":
                total_wrong += 1
                if subtype:
                    wrong_subtypes[subtype] += 1
            elif label == "extra":
                total_extra += 1
                if subtype:
                    extra_subtypes[subtype] += 1

    summary["counts"]["wrong_prediction_units"] = total_wrong
    summary["counts"]["extra_prediction_units"] = total_extra
    summary["counts"]["missed_gold_units"] = total_missed
    summary["counts"]["partially_missed_gold_units"] = total_partially_missed
    summary["counts"]["wrong_subtypes"] = dict(wrong_subtypes)
    summary["counts"]["extra_subtypes"] = dict(extra_subtypes)

    def grouped(field: str) -> Dict[str, Any]:
        buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            buckets[_clean_str(r.get(field)) or "unknown"].append(r)
        out: Dict[str, Any] = {}
        for k, rr in sorted(buckets.items()):
            out[k] = {
                "n_cases": len(rr),
                **{m: mean_or_zero([_to_float(x.get("scores", {}).get(m), 0.0) for x in rr]) for m in metrics},
            }
        return out

    summary["by_source"] = grouped("source")
    summary["by_qa_type"] = grouped("qa_type")
    summary["by_split"] = grouped("split")

    return summary


# ============================================================
# Main
# ============================================================


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_json", required=True, help="Prediction JSON / JSONL")
    ap.add_argument("--template_json", required=True, help="Trusted template JSON / JSONL")
    ap.add_argument("--image_root", default="", help="Optional root dir for relative image paths")
    ap.add_argument("--out_eval_jsonl", required=True, help="Per-case eval JSONL (append/resumable)")
    ap.add_argument("--out_eval_json", required=True, help="Per-case eval JSON")
    ap.add_argument("--out_summary_json", required=True, help="Dataset summary JSON")
    ap.add_argument("--base_url", default="https://dashscope.aliyuncs.com/compatible-mode/v1", help="DashScope OpenAI-compatible base URL")
    ap.add_argument("--model", default="qwen3.6-plus", help="Model name")
    ap.add_argument("--limit", type=int, default=0, help="Process only first N items (0 means all)")
    ap.add_argument("--sleep", type=float, default=0.0, help="Sleep seconds after each sample (per thread)")
    ap.add_argument("--workers", type=int, default=24, help="Worker thread count")
    ap.add_argument("--send_images", action="store_true", help="Also send images to the judge. Default is trusted-template-only.")
    args = ap.parse_args()

    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        print("ERROR: Please set env var DASHSCOPE_API_KEY.", file=sys.stderr)
        sys.exit(2)

    pred_rows = load_json_or_jsonl(args.pred_json)
    tpl_rows = load_json_or_jsonl(args.template_json)
    tpl_idx = build_template_index(tpl_rows)

    if not pred_rows:
        raise ValueError("Prediction file is empty.")
    if not tpl_idx:
        raise ValueError("Template file is empty or not indexable.")

    image_root = args.image_root.strip() or os.path.dirname(os.path.abspath(args.pred_json))

    selected = pred_rows[:args.limit] if args.limit and args.limit > 0 else pred_rows
    joined: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    missing_templates: List[str] = []
    for pred in selected:
        case_id = _clean_str(pred.get("id"))
        study_id = _clean_str(pred.get("study_id"))
        tpl = tpl_idx.get(study_id) or tpl_idx.get(case_id)
        if tpl is None:
            missing_templates.append(case_id or study_id or "<unknown>")
            continue
        joined.append((pred, tpl))

    if missing_templates:
        print(f"WARNING: {len(missing_templates)} predictions had no matched template and were skipped.", file=sys.stderr)
        for x in missing_templates[:20]:
            print(f"  - {x}", file=sys.stderr)

    done_ids = read_jsonl_done_ids_success_only(args.out_eval_jsonl, id_field="id")
    todo = [(p, t) for (p, t) in joined if _clean_str(p.get("id")) not in done_ids]

    Path(args.out_eval_jsonl).parent.mkdir(parents=True, exist_ok=True)
    out_lock = threading.Lock()

    if todo:
        with open(args.out_eval_jsonl, "a", encoding="utf-8") as out_fp:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futures = [
                    ex.submit(
                        process_one_case,
                        pred,
                        tpl,
                        api_key,
                        args.base_url,
                        args.model,
                        image_root,
                        args.send_images,
                        out_fp,
                        out_lock,
                        args.sleep,
                    )
                    for pred, tpl in todo
                ]

                pbar = tqdm(total=len(futures), desc=f"Clinical eval (workers={args.workers})", unit="case")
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
        print(f"Clinical evaluation finished. success={success_count} fail={fail_count}")
    else:
        print("No new cases to process. Rebuilding outputs from existing eval JSONL...")

    rows = load_success_rows(args.out_eval_jsonl, id_field="id")
    rows.sort(key=lambda x: _clean_str(x.get("id")))
    summary = summarize_rows(rows)

    save_json(args.out_eval_json, rows)
    save_json(args.out_summary_json, summary)

    print(
        f"Done. "
        f"eval_jsonl={args.out_eval_jsonl} "
        f"eval_json={args.out_eval_json} items={len(rows)} "
        f"summary_json={args.out_summary_json}"
    )


if __name__ == "__main__":
    main()
