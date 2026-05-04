#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Rebuild US_train (2-image ultrasound report templates) into:
1) meta JSONL: visibility judgement + visible_only_vqa + aggregated_vqa
2) llava-style JSON: one aggregated VQA per sample (for alignment stage)

Concurrent version:
- ThreadPoolExecutor with 80 workers
- Thread-safe append_jsonl and file_id cache
- Thread-local OpenAI client
- Retries with exponential backoff

NOTE:
- This script expects input samples to contain:
  - id: str
  - image: list[str] with length=2 (relative paths)
  - conversations: list[{"from":..., "value":...}] and we use the FIRST gpt.value as report_text
  - source (optional) and split (optional)
"""

import argparse
import json
import os
import sys
import time
import random
import threading
from pathlib import Path
from typing import Any, Dict, List, Set, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI
from tqdm import tqdm
import threading
import time
from collections import deque
import base64
import mimetypes

def image_to_data_url(img_path: str) -> str:
    mime, _ = mimetypes.guess_type(img_path)
    if mime is None:
        mime = "image/jpeg"
    with open(img_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"
class RPMRateLimiter:
    """
    Sliding-window RPM limiter.
    acquire() blocks until a request slot is available.
    """
    def __init__(self, rpm: int):
        self.rpm = int(rpm)
        self.lock = threading.Lock()
        self.ts = deque()  # timestamps of recent requests (monotonic)

    def acquire(self):
        while True:
            with self.lock:
                now = time.monotonic()
                window = 60.0
                # drop old timestamps
                while self.ts and (now - self.ts[0]) >= window:
                    self.ts.popleft()
                if len(self.ts) < self.rpm:
                    self.ts.append(now)
                    return
                # need to wait until oldest expires
                wait_s = window - (now - self.ts[0])
            time.sleep(max(0.01, wait_s))

# ---- set these according to your account limits ----
GLOBAL_RPM_LIMIT = 500                  # your RPM
GLOBAL_MAX_INFLIGHT = 50               # recommended: 8~32, start with 16

rpm_limiter = RPMRateLimiter(GLOBAL_RPM_LIMIT)
inflight_sem = threading.Semaphore(GLOBAL_MAX_INFLIGHT)

def with_api_guard(fn):
    """
    Wrap any *single* HTTP request (upload or chat).
    Controls both RPM and max concurrent in-flight requests.
    """
    rpm_limiter.acquire()
    with inflight_sem:
        return fn()

# ---------------- I/O helpers ----------------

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
    """
    Only treat SUCCESS records as done:
    - must contain id_field AND a dict field named "result"
    Error rows will NOT be treated as done, so they can be retried.
    """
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


# ---------------- Prompting & JSON parsing ----------------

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
        return t[l: r + 1]
    return t

SYSTEM_PROMPT = """你是“超声报告可见性裁剪 + VQA 对齐数据生成”助手。你会看到两张超声图像与一段报告文本(report)。
你的目标：只保留“在这两张图中能被合理观察/验证”的报告内容，并基于这些可见内容生成对齐阶段的简短VQA。

硬规则（必须遵守）：
1) 严格遵循 report：不得引入 report 未出现的器官/病变/程度/数值/结论；不得凭常识补全；不得诊断。
2) 严格可见性：只有当某条 report 描述在当前两张图中“可被合理观察/验证”时，才允许标记为 VISIBLE。
   - 需要彩色多普勒(CDFI)、频谱、多切面扫查、腋窝视图、导管专门切面才能得出的描述，如果当前两张图不具备对应模式/部位，则必须标记为 NOT_VISIBLE。
3) 占位符原样保留（如 _2DS_、_Loc_），禁止猜测填充。
4) 输出必须是严格 JSON（不要输出解释、不要输出多余文字）。
5) visual_cue 只能写“图像上能直接看到的线索”，禁止出现“符合/提示/考虑/可能为/囊肿/脂肪肝/占位”等推断或诊断措辞。

你需要输出四部分：
A) report_points：把 report 拆成若干“原子描述点”（atomic points），每点只表达一个事实。
B) visibility_judgement：逐点评估在两张图中是否可见，并给出依据（基于图像可见线索，不可凭想象）。
C) visible_only_vqa：只用 VISIBLE 的点生成 VQA（1~8条）。
D) aggregated_vqa：将所有 visible=true 的点汇总成一条训练用 VQA（1条），并提供 visual_cue 作为证据补充（不进入 answer，只放在字段里）。
并计算 coverage_confidence = visible_count / total_count。
"""

def build_user_prompt(modality: str, report_text: str) -> str:
    return f"""Input:
- modality: {modality}          # liver / mammary / thyroid
- num_images: 2
- report_text:
{report_text}

Task:
1) 将 report_text 拆成 atomic report_points（尽量 4~12 个点，去掉重复，保持原文信息）。
2) 对每个 point 判断是否可在这两张图中观察/验证：
   - 输出字段 visible: true/false
   - 若 true：指出在 image_1 / image_2 / both 哪个图可见，并给出“可见线索短语”（仅客观线索，不要推断）
   - 若 false：给出原因（例如：需要CDFI模式、需要腋窝视图、需要更大扫查范围等）
3) 计算 coverage_confidence = visible_count / total_count （保留3位小数）。
4) 仅基于 visible=true 的点生成 VQA（严格对齐阶段简短模式）：
   - 每条 VQA 都要包含两个 "<image>" token，各占一行："\\n<image>\\n<image>"
   - question：短、单点、客观；不要复合问句
   - answer：从 report_text 直接抽取或等价复述（不扩展）
   - evidence：report_text 的原文支撑片段（尽量短）
   - image_ref："image_1" / "image_2" / "both"
   - confidence：单条 confidence <= coverage_confidence
5) 生成 aggregated_vqa（1条）：
   - question：一个问题，覆盖所有可见点，仍需包含"\\n<image>\\n<image>"
   - answer：一句或两句中文，严格复述所有可见点（只来自 report_text，不新增）
   - visual_cue：汇总所有可见点的“图像线索短语”，用分号分隔（仅客观线索）
   - evidence：从 report_text 抽取能覆盖全部可见点的关键原文片段（可拼接，尽量短）
   - confidence：= coverage_confidence

Output JSON schema (STRICT):
{{
  "modality": "...",
  "report_points": [{{"id":"P1","point":"..."}}],
  "visibility_judgement": [
    {{
      "id":"P1",
      "visible": true/false,
      "image_ref":"image_1" | "image_2" | "both" | "none",
      "visual_cue":"...",
      "reason_if_not_visible":"...",
      "evidence":"..."
    }}
  ],
  "coverage_confidence": 0.000,
  "visible_count": 0,
  "total_count": 0,
  "visible_only_vqa": [
    {{"image_ref":"image_1"|"image_2"|"both","question":"...\\n<image>\\n<image>","answer":"...","confidence":0.0,"evidence":"..."}}
  ],
  "aggregated_vqa": {{"question":"...\\n<image>\\n<image>","answer":"...","visual_cue":"...","evidence":"...","confidence":0.0}},
  "vqa": [{{"question":"...\\n<image>\\n<image>","answer":"..."}}]
}}
Return JSON only.
"""

def normalize_counts(obj: Dict[str, Any]) -> Dict[str, Any]:
    jud = obj.get("visibility_judgement") or []
    total = len(jud)
    visible = sum(1 for x in jud if bool(x.get("visible")))
    obj["total_count"] = int(total)
    obj["visible_count"] = int(visible)
    obj["coverage_confidence"] = round(visible / total, 3) if total > 0 else 0.0

    cap = float(obj["coverage_confidence"])
    vqas = obj.get("visible_only_vqa") or []
    for qa in vqas:
        try:
            c = float(qa.get("confidence", 0.0))
        except Exception:
            c = 0.0
        if c > cap:
            qa["confidence"] = cap

    if isinstance(obj.get("aggregated_vqa"), dict):
        obj["aggregated_vqa"]["confidence"] = cap
        q = obj["aggregated_vqa"].get("question", "")
        a = obj["aggregated_vqa"].get("answer", "")
        obj["vqa"] = [{"question": q, "answer": a}]
    return obj


# ---------------- OpenAI / Kimi calls ----------------

_thread_local = threading.local()

def get_client(api_key: str, base_url: str) -> OpenAI:
    c = getattr(_thread_local, "client", None)
    if c is None:
        _thread_local.client = OpenAI(api_key=api_key, base_url=base_url)
        c = _thread_local.client
    return c

def upload_image_file(client: OpenAI, img_path: str) -> str:
    def _call():
        with open(img_path, "rb") as f:
            fo = client.files.create(file=f, purpose="image")
        return fo.id
    return with_api_guard(_call)

def repair_to_json(client: OpenAI, model: str, raw_text: str) -> Dict[str, Any]:
    repair_system = (
        "You are a JSON repair engine. "
        "Output ONLY a valid JSON object conforming to the user's schema. "
        "No markdown. No extra text."
    )
    repair_user = f"Fix into STRICT JSON object. Output JSON only.\n\nRAW_OUTPUT:\n{raw_text}"
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": repair_system},
            {"role": "user", "content": repair_user},
        ],
        response_format={"type": "json_object"},
    )
    txt = resp.choices[0].message.content or ""
    return json.loads(txt)

def try_chat_json(client: OpenAI, model: str, user_text: str, abs_imgs: List[str]) -> Dict[str, Any]:
    content: List[Dict[str, Any]] = []
    # two images
    for p in abs_imgs:
        content.append({"type": "image_url", "image_url": {"url": image_to_data_url(p)}})
    content.append({"type": "text", "text": user_text})

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        response_format={"type": "json_object"},
    )

    text = resp.choices[0].message.content or ""
    cand = extract_json_candidate(text)
    try:
        return json.loads(cand)
    except Exception:
        return repair_to_json(client, model, text)


# ---------------- Dataset helpers ----------------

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


# ---------------- Concurrency worker ----------------

def is_retryable_error(msg: str) -> bool:
    m = (msg or "").lower()
    # heuristic: rate limit / server / transient network
    keys = ["rate limit", "429", "temporarily", "timeout", "timed out", "connection", "502", "503", "504", "server"]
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
            # exponential backoff + jitter
            sleep_s = base_sleep * (2 ** i) + random.uniform(0, 0.3)
            time.sleep(sleep_s)
    raise last_err  # pragma: no cover

def process_one_sample(
    sample: Dict[str, Any],
    api_key: str,
    base_url: str,
    model: str,
    image_root: str,
    min_coverage: float,
    file_cache: Dict[str, str],
    file_cache_lock: threading.Lock,
    file_cache_json: str,
    out_meta_fp,
    out_meta_lock: threading.Lock,
    sleep_s: float,
) -> Tuple[str, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Returns (sid, meta_out_if_success, llava_item_if_kept)
    On failure, writes error row to meta jsonl and returns (sid, None, None)
    """
    sid = str(sample.get("id", "")).strip()
    if not sid:
        return "", None, None

    def _run() -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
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
            "split": sample.get("split"),
            "result": obj,
        }

        llava_item: Optional[Dict[str, Any]] = None
        if float(obj.get("coverage_confidence", 0.0)) >= float(min_coverage):
            agg = obj.get("aggregated_vqa") or {}
            q = agg.get("question", "")
            a = agg.get("answer", "")
            if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip():
                llava_item = {
                    "id": sid,
                    "image": rel_imgs,
                    "source": modality,
                    "split": sample.get("split", "train"),
                    "coverage_confidence": obj.get("coverage_confidence", 0.0),
                    "visible_count": obj.get("visible_count", 0),
                    "total_count": obj.get("total_count", 0),
                    "conversations": [
                        {"from": "human", "value": q},
                        {"from": "gpt", "value": a},
                    ],
                    "visual_cue": agg.get("visual_cue", ""),
                    "evidence": agg.get("evidence", ""),
                }

        return meta_out, llava_item

    try:
        meta_out, llava_item = _run()
        append_jsonl_locked(out_meta_fp, out_meta_lock, meta_out)
        if sleep_s > 0:
            time.sleep(sleep_s)
        return sid, meta_out, llava_item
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
        return sid, None, None


# ---------------- Main ----------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_json", required=True, help="Input US_train.json (or JSONL) with llava-style samples")
    ap.add_argument("--image_root", default="", help="Root dir containing images (default: dirname(in_json))")
    ap.add_argument("--out_meta_jsonl", required=True, help="Output meta JSONL (append/resumable)")
    ap.add_argument("--out_llava_json", required=True, help="Output llava JSON (overwritten at end)")
    ap.add_argument("--base_url", default="https://api.moonshot.cn/v1", help="Moonshot base_url")
    ap.add_argument("--model", default="kimi-k2.5", help="Model name")
    ap.add_argument("--min_coverage", type=float, default=0.0, help="Skip samples with coverage_confidence < min_coverage")
    ap.add_argument("--limit", type=int, default=0, help="Process only first N (0 means all)")
    ap.add_argument("--sleep", type=float, default=0.0, help="Sleep seconds after each sample (per thread)")
    ap.add_argument("--file_cache_json", default="", help="Persistent mapping: abs_image_path -> file_id")
    ap.add_argument("--workers", type=int, default=80, help="Number of worker threads (default: 80)")
    args = ap.parse_args()

    api_key = os.getenv("MOONSHOT_API_KEY", "").strip()
    if not api_key:
        print("ERROR: Please set env var MOONSHOT_API_KEY.", file=sys.stderr)
        sys.exit(2)

    # Load input (supports JSON list or JSONL)
    data = load_json_or_jsonl(args.in_json)
    if not isinstance(data, list):
        raise ValueError("Input must be a JSON list or JSONL.")

    in_dir = os.path.dirname(os.path.abspath(args.in_json))
    image_root = args.image_root.strip() or in_dir

    done_ids = read_jsonl_done_ids_success_only(args.out_meta_jsonl, id_field="id")

    file_cache: Dict[str, str] = {}
    if args.file_cache_json and os.path.exists(args.file_cache_json):
        try:
            file_cache = load_json(args.file_cache_json)
        except Exception:
            file_cache = {}
    if not isinstance(file_cache, dict):
        file_cache = {}

    file_cache_lock = threading.Lock()
    out_meta_lock = threading.Lock()

    # Prepare work list
    it = data[: args.limit] if args.limit and args.limit > 0 else data
    todo = [s for s in it if str(s.get("id", "")).strip() and str(s.get("id", "")).strip() not in done_ids]

    llava_items: List[Dict[str, Any]] = []
    llava_lock = threading.Lock()

    Path(args.out_meta_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_meta_jsonl, "a", encoding="utf-8") as out_meta_fp:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = []
            for sample in todo:
                futures.append(
                    ex.submit(
                        process_one_sample,
                        sample,
                        api_key,
                        args.base_url,
                        args.model,
                        image_root,
                        args.min_coverage,
                        file_cache,
                        file_cache_lock,
                        args.file_cache_json,
                        out_meta_fp,
                        out_meta_lock,
                        args.sleep,
                    )
                )

            pbar = tqdm(total=len(futures), desc=f"Rebuilding (workers={args.workers})", unit="sample")
            for fut in as_completed(futures):
                sid, meta_out, llava_item = fut.result()
                if llava_item is not None:
                    with llava_lock:
                        llava_items.append(llava_item)
                pbar.update(1)
            pbar.close()

    save_json(args.out_llava_json, llava_items)
    print(f"Done. meta_jsonl={args.out_meta_jsonl} llava_json={args.out_llava_json} items={len(llava_items)}")

if __name__ == "__main__":
    main()