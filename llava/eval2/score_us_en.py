#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import re
from typing import Any, Dict, List, Tuple

import numpy as np
from tqdm import tqdm


def read_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    """
    Robust loader for:
      - JSON array (.json): top-level is a list of dict
      - JSON object (.json): top-level is a dict (possibly pretty-printed across lines)
      - JSONL (.jsonl): each non-empty line is a dict

    Strategy:
      - If first non-ws char is '[' -> json.load (must be JSON array)
      - Else try JSONL line-by-line first (works for JSONL and also single-line JSON object)
      - If JSONL parsing fails, fall back to json.load for pretty-printed JSON object
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Input file not found: {path}")

    # read first non-whitespace char
    with open(path, "r", encoding="utf-8-sig") as f:
        first_non_ws = ""
        while True:
            ch = f.read(1)
            if ch == "":
                break
            if not ch.isspace():
                first_non_ws = ch
                break

    if first_non_ws == "":
        return []

    # JSON array -> must use json.load
    if first_non_ws == "[":
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list at top-level for {path}, got {type(data)}")
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError(f"JSON list item at index {i} is not dict: {type(item)}")
        return data

    # Otherwise: try JSONL first (covers JSONL and single-line JSON object)
    rows: List[Dict[str, Any]] = []
    jsonl_ok = True
    with open(path, "r", encoding="utf-8-sig") as f:
        for ln, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                jsonl_ok = False
                break
            if not isinstance(obj, dict):
                raise ValueError(f"Line {ln} in {path} is not a dict: {type(obj)}")
            rows.append(obj)

    if jsonl_ok and rows:
        return rows
    if jsonl_ok and not rows:
        return []

    # Fallback: pretty-printed JSON object (or other valid JSON)
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if isinstance(data, list):
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError(f"JSON list item at index {i} is not dict: {type(item)}")
        return data
    if isinstance(data, dict):
        return [data]
    raise ValueError(f"Unsupported JSON top-level type: {type(data)} for {path}")


def write_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def clean_text(s: str) -> str:
    if s is None:
        return ""
    s = str(s)
    s = s.replace("\u00a0", " ").strip()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def simple_tokenize_en(s: str) -> List[str]:
    s = clean_text(s).lower()
    return re.findall(r"[a-z]+(?:'[a-z]+)?|\d+|[^\s]", s)


def extract_reference_from_test(row: Dict[str, Any]) -> str:
    if "reference" in row and row["reference"]:
        return clean_text(row["reference"])

    conv = row.get("conversations")
    if isinstance(conv, list) and conv:
        for item in reversed(conv):
            frm = (item.get("from") or "").lower()
            if frm in ("gpt", "assistant"):
                return clean_text(item.get("value", ""))
        return clean_text(conv[-1].get("value", ""))
    return ""


def extract_prediction_from_pred(row: Dict[str, Any]) -> str:
    if "prediction" in row:
        return clean_text(row.get("prediction", ""))

    for k in ("pred", "output", "answer", "response", "generation", "text"):
        if k in row:
            return clean_text(row.get(k, ""))

    if "outputs" in row and isinstance(row["outputs"], dict):
        for k in ("prediction", "pred", "text", "output"):
            if k in row["outputs"]:
                return clean_text(row["outputs"][k])

    raise ValueError("Cannot extract prediction from pred sample.")


def build_test_map(test_rows: List[Dict[str, Any]]) -> Dict[int, str]:
    out: Dict[int, str] = {}
    for i, r in enumerate(test_rows):
        out[i] = extract_reference_from_test(r)
    return out


def build_pred_map(pred_rows: List[Dict[str, Any]]) -> Tuple[Dict[int, str], Dict[str, int]]:
    out: Dict[int, str] = {}
    bad_pred_format = 0
    empty_pred = 0

    for r in pred_rows:
        if "idx" not in r:
            bad_pred_format += 1
            continue
        idx = int(r["idx"])
        try:
            p = extract_prediction_from_pred(r)
        except Exception:
            bad_pred_format += 1
            continue
        if not p:
            empty_pred += 1
        out[idx] = p

    stats = {
        "total_pred_rows": len(pred_rows),
        "bad_pred_format": bad_pred_format,
        "empty_pred": empty_pred,
    }
    return out, stats


def match_pairs(test_map: Dict[int, str], pred_map: Dict[int, str]) -> Tuple[List[str], List[str], Dict[str, int]]:
    preds: List[str] = []
    refs: List[str] = []
    missing_pred = 0
    missing_ref = 0
    used_pairs = 0

    for idx, ref in test_map.items():
        if idx not in pred_map:
            missing_pred += 1
            continue
        pred = pred_map[idx]
        if ref is None or ref == "":
            missing_ref += 1
            continue
        preds.append(clean_text(pred))
        refs.append(clean_text(ref))
        used_pairs += 1

    stats = {
        "used_pairs": used_pairs,
        "missing_pred": missing_pred,
        "missing_ref": missing_ref,
    }
    return preds, refs, stats


def bleu1(preds: List[str], refs: List[str]) -> float:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

    smooth = SmoothingFunction().method1
    scores = []
    for p, r in zip(preds, refs):
        pt = simple_tokenize_en(p)
        rt = simple_tokenize_en(r)
        if not pt or not rt:
            scores.append(0.0)
            continue
        scores.append(
            sentence_bleu([rt], pt, weights=(1.0, 0, 0, 0), smoothing_function=smooth)
        )
    return float(np.mean(scores)) if scores else 0.0


def rouge_1_f1(preds: List[str], refs: List[str]) -> float:
    f1s = []
    for p, r in zip(preds, refs):
        pt = simple_tokenize_en(p)
        rt = simple_tokenize_en(r)
        if not pt or not rt:
            f1s.append(0.0)
            continue
        pc: Dict[str, int] = {}
        rc: Dict[str, int] = {}
        for t in pt:
            pc[t] = pc.get(t, 0) + 1
        for t in rt:
            rc[t] = rc.get(t, 0) + 1
        overlap = 0
        for t, c in pc.items():
            if t in rc:
                overlap += min(c, rc[t])
        prec = overlap / max(1, len(pt))
        rec = overlap / max(1, len(rt))
        if prec + rec == 0:
            f1s.append(0.0)
        else:
            f1s.append(2 * prec * rec / (prec + rec))
    return float(np.mean(f1s)) if f1s else 0.0


def lcs_len(a: List[str], b: List[str]) -> int:
    n, m = len(a), len(b)
    dp = [0] * (m + 1)
    for i in range(1, n + 1):
        prev = 0
        for j in range(1, m + 1):
            cur = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = cur
    return dp[m]


def rouge_l_f1(preds: List[str], refs: List[str]) -> float:
    f1s = []
    for p, r in zip(preds, refs):
        pt = simple_tokenize_en(p)
        rt = simple_tokenize_en(r)
        if not pt or not rt:
            f1s.append(0.0)
            continue
        l = lcs_len(pt, rt)
        prec = l / max(1, len(pt))
        rec = l / max(1, len(rt))
        if prec + rec == 0:
            f1s.append(0.0)
        else:
            f1s.append(2 * prec * rec / (prec + rec))
    return float(np.mean(f1s)) if f1s else 0.0


def meteor_lite(preds: List[str], refs: List[str]) -> float:
    scores = []
    for p, r in zip(preds, refs):
        pt = simple_tokenize_en(p)
        rt = simple_tokenize_en(r)
        if not pt or not rt:
            scores.append(0.0)
            continue

        rt_set: Dict[str, int] = {}
        for t in rt:
            rt_set[t] = rt_set.get(t, 0) + 1

        matches = []
        used: Dict[str, int] = {}
        for i, t in enumerate(pt):
            if rt_set.get(t, 0) > used.get(t, 0):
                used[t] = used.get(t, 0) + 1
                matches.append(i)

        m = len(matches)
        if m == 0:
            scores.append(0.0)
            continue

        prec = m / len(pt)
        rec = m / len(rt)
        fmean = (10 * prec * rec) / (rec + 9 * prec + 1e-12)

        chunks = 1
        for i in range(1, len(matches)):
            if matches[i] != matches[i - 1] + 1:
                chunks += 1
        frag = chunks / m
        penalty = 0.5 * (frag ** 3)

        scores.append((1 - penalty) * fmean)

    return float(np.mean(scores)) if scores else 0.0


def bertscore(
    preds: List[str],
    refs: List[str],
    device: str,
    model_type: str,
    batch_size: int,
    rescale_with_baseline: bool,
) -> Tuple[float, float, float]:
    from bert_score import score as bert_score_score

    P, R, F1 = bert_score_score(
        preds,
        refs,
        lang="en",
        model_type=model_type,
        device=device,
        batch_size=batch_size,
        rescale_with_baseline=rescale_with_baseline,
        verbose=True,
    )
    return float(P.mean().item()), float(R.mean().item()), float(F1.mean().item())


def compute_metrics(
    preds: List[str],
    refs: List[str],
    device: str,
    bertscore_model: str,
    bertscore_bs: int,
    bertscore_rescale: bool,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    out["n"] = len(preds)
    out["bleu1"] = bleu1(preds, refs)
    out["rouge1_f1"] = rouge_1_f1(preds, refs)
    out["rougeL_f1"] = rouge_l_f1(preds, refs)
    out["meteor"] = meteor_lite(preds, refs)
    out["meteor_backend"] = "lite"

    p, r, f1 = bertscore(
        preds=preds,
        refs=refs,
        device=device,
        model_type=bertscore_model,
        batch_size=bertscore_bs,
        rescale_with_baseline=bertscore_rescale,
    )
    out["bertscore_p"] = p
    out["bertscore_r"] = r
    out["bertscore_f1"] = f1
    out["bertscore_model"] = bertscore_model
    out["bertscore_rescale_with_baseline"] = bertscore_rescale
    out["bertscore_batch_size"] = bertscore_bs
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_jsonl", required=True)
    ap.add_argument("--pred_files", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sanity_k", type=int, default=3)

    ap.add_argument(
        "--bertscore_model",
        default="roberta-large",
        help="HF model id (e.g., roberta-large) OR local path to a cached snapshot dir.",
    )
    ap.add_argument("--bertscore_bs", type=int, default=16)
    ap.add_argument(
        "--bertscore_rescale",
        action="store_false",
        help="Use rescale_with_baseline=True (recommended). "
             "NOTE: This flag sets it to False because of store_false.",
    )

    ap.add_argument("--hf_home", default=None, help="Optional: set HF_HOME to a writable cache dir.")
    args = ap.parse_args()

    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home

    if len(args.pred_files) != len(args.names):
        raise ValueError("pred_files and names must have same length")

    print(f"Loading test set: {args.test_jsonl}")
    test_rows = read_json_or_jsonl(args.test_jsonl)
    print(f"Test samples: {len(test_rows)}")
    test_map = build_test_map(test_rows)

    all_results: Dict[str, Any] = {}

    for name, pf in zip(args.names, args.pred_files):
        print(f"\nScoring: {name}")
        print(f"Pred file: {pf}")
        pred_rows = read_json_or_jsonl(pf)
        pred_map, pred_stats = build_pred_map(pred_rows)
        preds, refs, match_stats = match_pairs(test_map, pred_map)

        match_stats.update(pred_stats)
        match_stats["total_pred_rows"] = len(pred_rows)
        match_stats["total_test_rows"] = len(test_rows)

        print(f"Match stats: {match_stats}")
        k = min(args.sanity_k, len(preds))
        if k > 0:
            print(f"Sanity check (first {k} pairs):")
            for i in range(k):
                print(f"  [{i}] PRED: {preds[i][:160]}")
                print(f"      REF : {refs[i][:160]}")

        if len(preds) == 0:
            raise RuntimeError("No matched pairs. Check idx alignment between test and preds.")

        try:
            metrics = compute_metrics(
                preds,
                refs,
                device=args.device,
                bertscore_model=args.bertscore_model,
                bertscore_bs=args.bertscore_bs,
                bertscore_rescale=args.bertscore_rescale,
            )
        except Exception:
            print("\nBERTScore/metrics computation failed with the following error:\n")
            raise

        metrics["match_stats"] = match_stats
        all_results[name] = metrics

    out_path = os.path.join(args.out_dir, "metrics.json")
    write_json(all_results, out_path)
    print(f"\nSaved: {out_path}")
    print(json.dumps(all_results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()