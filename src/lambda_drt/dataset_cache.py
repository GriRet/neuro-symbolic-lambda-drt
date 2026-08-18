from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

from .cache_keys import ensure_shared_cache_payload_compatible
from .config import env_flag


def count_jsonl_nonempty_rows(path: str) -> int:
    n = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            if raw.strip():
                n += 1
    return int(n)


def scan_grouped_cache_jsonl(path: str, *, row_kind: str, context: str) -> int:
    fail_on_gold_truncation = env_flag("CACHE_FAIL_ON_GOLD_TRUNCATION", default=True)
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception as exc:
                raise ValueError(f"{context} invalid JSON at {path}:{lineno}: {type(exc).__name__}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{context} non-object row at {path}:{lineno}")

            if row_kind == "shared":
                keys = ["texts", "gold_mask", "aids", "kinds", "families", "semantic_pref", "backtrack_cost"]
            elif row_kind == "sft":
                keys = ["input_ids", "attention_mask", "gold_mask", "aids", "kinds", "families", "input_lens", "truncated"]
            elif row_kind == "grpo":
                keys = [
                    "input_ids",
                    "attention_mask",
                    "gold_mask",
                    "aids",
                    "families",
                    "input_lens",
                    "truncated",
                    "semantic_pref",
                    "backtrack_cost",
                ]
            else:
                raise ValueError(f"unknown grouped cache row_kind={row_kind!r}")

            arrays: Dict[str, List[Any]] = {}
            for key in keys:
                val = row.get(key)
                if not isinstance(val, list):
                    raise ValueError(f"{context} missing/list-typed field {key!r} at {path}:{lineno}")
                arrays[key] = val
            lens = {key: len(val) for key, val in arrays.items()}
            if not lens or min(lens.values()) <= 0:
                raise ValueError(f"{context} empty candidate field at {path}:{lineno}: {lens}")
            if len(set(lens.values())) != 1:
                raise ValueError(f"{context} candidate-field length mismatch at {path}:{lineno}: {lens}")
            gold_mask = [bool(x) for x in arrays["gold_mask"]]
            if int(sum(gold_mask)) <= 0:
                raise ValueError(f"{context} zero-gold row at {path}:{lineno}")

            group_id = str(row.get("group_id", "")).strip()
            if not group_id:
                raise ValueError(f"{context} missing group_id at {path}:{lineno}")
            gold_aids_raw = row.get("gold_aids", [])
            if isinstance(gold_aids_raw, str):
                try:
                    gold_aids = json.loads(gold_aids_raw)
                except Exception as exc:
                    raise ValueError(
                        f"{context} invalid gold_aids JSON at {path}:{lineno}: {gold_aids_raw!r}"
                    ) from exc
            else:
                gold_aids = gold_aids_raw
            if not isinstance(gold_aids, list) or not [str(x) for x in gold_aids if str(x)]:
                raise ValueError(f"{context} missing gold_aids at {path}:{lineno}")
            row_aids = [str(x) for x in arrays["aids"]]
            gold_from_mask = {row_aids[i] for i, is_gold in enumerate(gold_mask) if is_gold and i < len(row_aids)}
            gold_from_field = {str(x) for x in gold_aids if str(x)}
            if gold_from_mask != gold_from_field:
                raise ValueError(
                    f"{context} gold_aids mismatch at {path}:{lineno}: "
                    f"mask={sorted(gold_from_mask)} field={sorted(gold_from_field)}"
                )

            if row_kind in {"sft", "grpo"}:
                for idx, (ids, attn) in enumerate(zip(arrays["input_ids"], arrays["attention_mask"]), start=1):
                    if not isinstance(ids, list) or not isinstance(attn, list):
                        raise ValueError(f"{context} non-list token sequence at {path}:{lineno} candidate={idx}")
                    if len(ids) <= 0 or len(ids) != len(attn):
                        raise ValueError(
                            f"{context} token/attention length mismatch at {path}:{lineno} "
                            f"candidate={idx}: input_ids={len(ids)} attention_mask={len(attn)}"
                        )
                truncated = [bool(x) for x in arrays.get("truncated", [])]
                if fail_on_gold_truncation and any(
                    bool(gold_mask[idx]) and idx < len(truncated) and bool(truncated[idx])
                    for idx in range(len(gold_mask))
                ):
                    raise ValueError(f"{context} gold candidate was token-truncated at {path}:{lineno}")

            n += 1
    return int(n)


def gold_aids_json_from_mask(aids: Sequence[Any], gold_mask: Sequence[Any]) -> str:
    gold = [str(aids[i]) for i, is_gold in enumerate(gold_mask) if bool(is_gold) and i < len(aids) and str(aids[i])]
    return json.dumps(gold, ensure_ascii=False)


def strict_cache_hit_row_validation_enabled() -> bool:
    return env_flag("STRICT_CACHE_HIT_ROW_COUNTS", default=True)


def _load_cache_meta_for_hit(
    meta_path: str,
    *,
    context: str,
    cache_key: str,
    cache_payload: Dict[str, Any],
    shared_cache_key: str,
) -> Dict[str, Any]:
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = dict(json.load(f) or {})
    if str(meta.get("cache_key", "")) != str(cache_key):
        raise ValueError(f"{context} cache key mismatch: {meta.get('cache_key', '')} != {cache_key}")
    if dict(meta.get("payload", {}) or {}) != dict(cache_payload or {}):
        raise ValueError(f"{context} payload mismatch for key={cache_key}")
    if str(meta.get("shared_cache_key", "")) != str(shared_cache_key):
        raise ValueError(
            f"{context} shared cache key mismatch: "
            f"{meta.get('shared_cache_key', '')} != {shared_cache_key}"
        )
    return meta


def validate_sft_dataset_cache_hit(
    *,
    meta_path: str,
    cache_key: str,
    cache_payload: Dict[str, Any],
    shared_cache_key: str,
    train_path: str,
    dev_path: str,
    test_path: str,
    context: str,
) -> Dict[str, int]:
    meta = _load_cache_meta_for_hit(
        meta_path,
        context=context,
        cache_key=cache_key,
        cache_payload=cache_payload,
        shared_cache_key=shared_cache_key,
    )
    rows_meta = dict(meta.get("rows", {}) or {})
    rows = {
        "train": int(rows_meta.get("train", 0)),
        "dev": int(rows_meta.get("dev", 0)),
        "test": int(rows_meta.get("test", 0)),
    }
    if min(rows.values()) <= 0:
        raise ValueError(f"{context} has empty split rows: {rows}")
    if strict_cache_hit_row_validation_enabled():
        actual = {
            "train": scan_grouped_cache_jsonl(train_path, row_kind="sft", context=context),
            "dev": scan_grouped_cache_jsonl(dev_path, row_kind="sft", context=context),
            "test": scan_grouped_cache_jsonl(test_path, row_kind="sft", context=context),
        }
        if actual != rows:
            raise ValueError(f"{context} row-count mismatch: meta={rows} actual={actual}")
    return rows


def validate_grpo_dataset_cache_hit(
    *,
    meta_path: str,
    cache_key: str,
    cache_payload: Dict[str, Any],
    shared_cache_key: str,
    points_path: str,
    context: str,
) -> Dict[str, int]:
    meta = _load_cache_meta_for_hit(
        meta_path,
        context=context,
        cache_key=cache_key,
        cache_payload=cache_payload,
        shared_cache_key=shared_cache_key,
    )
    rows_meta = dict(meta.get("rows", {}) or {})
    rows = {"train_points": int(rows_meta.get("train_points", 0))}
    if rows["train_points"] <= 0:
        raise ValueError(f"{context} has no train points: {rows}")
    if strict_cache_hit_row_validation_enabled():
        actual = {"train_points": scan_grouped_cache_jsonl(points_path, row_kind="grpo", context=context)}
        if actual != rows:
            raise ValueError(f"{context} row-count mismatch: meta={rows} actual={actual}")
    return rows


def validate_shared_point_dataset_cache_hit(
    *,
    meta_path: str,
    cache_key: str,
    train_path: str,
    dev_path: str,
    test_path: str,
    context: str,
    cache_payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = dict(json.load(f) or {})
    if str(meta.get("cache_key", "")) != str(cache_key):
        raise ValueError(f"{context} cache key mismatch: {meta.get('cache_key', '')} != {cache_key}")
    payload = dict(meta.get("payload", {}) or {})
    ensure_shared_cache_payload_compatible(payload, shared_cache_key=str(cache_key))
    if cache_payload is not None and payload != dict(cache_payload or {}):
        raise ValueError(f"{context} payload mismatch for key={cache_key}")
    rows_meta = dict(meta.get("rows", {}) or {})
    rows = {
        "train": int(rows_meta.get("train", 0)),
        "dev": int(rows_meta.get("dev", 0)),
        "test": int(rows_meta.get("test", 0)),
    }
    if min(rows.values()) <= 0:
        raise ValueError(f"{context} has empty split rows: {rows}")
    if strict_cache_hit_row_validation_enabled():
        actual = {
            "train": scan_grouped_cache_jsonl(train_path, row_kind="shared", context=context),
            "dev": scan_grouped_cache_jsonl(dev_path, row_kind="shared", context=context),
            "test": scan_grouped_cache_jsonl(test_path, row_kind="shared", context=context),
        }
        if actual != rows:
            raise ValueError(f"{context} row-count mismatch: meta={rows} actual={actual}")
    examples_meta = dict(meta.get("examples", {}) or {})
    examples = {
        "train": int(examples_meta.get("train", 0)),
        "dev": int(examples_meta.get("dev", 0)),
        "test": int(examples_meta.get("test", 0)),
    }
    return {"meta": meta, "payload": payload, "rows": rows, "examples": examples}

