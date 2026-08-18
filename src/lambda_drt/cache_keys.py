from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .config import (
    BASE_MODEL,
    CANDIDATE_ORDER_RANDOMIZE,
    CANDIDATE_ORDER_SEED,
    DATASET_CACHE_ROOT,
    DECISION_NO_PROGRESS_GUARD_ENABLED,
    DECISION_NO_PROGRESS_MAX_REPEAT_VISITS,
    DECISION_NO_PROGRESS_MAX_STALL_STEPS,
    DECISION_STEPS_GUARD_BIAS,
    DECISION_STEPS_GUARD_CAP,
    DECISION_STEPS_GUARD_MODE,
    DECISION_STEPS_GUARD_SCALE,
    DECODE_CLOSE_ACTION_BONUS,
    DECODE_FINISH_ACTION_BONUS,
    DECODE_PROGRESS_BONUS_SCALE,
    DECODE_WELL_FORMED_BONUS,
    DEV_DECISION_EVAL_MAX_POINTS,
    DEV_TRAJ_EVAL_MAX_EXAMPLES,
    EVAL_SUBSET_SEED,
    GRPO_DATASET_CACHE_SCHEMA,
    MAX_DECISION_STEPS_PER_EX,
    MAX_LEN,
    MAX_SYMBOLIC_CANDIDATES_EVAL,
    MAX_SYMBOLIC_CANDIDATES_TRAIN,
    SHARED_POINT_DATASET_CACHE_SCHEMA,
    SFT_DATASET_CACHE_SCHEMA,
    TEST_DECISION_EVAL_MAX_POINTS,
    TEST_TRAJ_EVAL_MAX_EXAMPLES,
    TRAJ_BEAM_SIZE,
    TRAJ_DECODE_EMERGENCY_MAX_STEPS,
    TRAJ_DECODE_MAX_STEPS,
    TRAJ_DECODE_ORACLE_MARGIN,
    TRAJ_REQUIRE_GOLD_REPLAY,
    BacktrackCFG,
    env_flag,
    parse_bool_like,
)


def normalize_decision_steps_guard_mode(raw: str) -> str:
    key = str(raw or "").strip().lower()
    if key in {"none", "off", "disable", "disabled", "no", "false", "0", "unbounded", "infinite"}:
        return "none"
    if key in {"dynamic", "adaptive", "length", "len", "auto"}:
        return "dynamic"
    return "fixed"


def decision_steps_guard_payload_dict(
    *,
    mode: Optional[str] = None,
    base_max_steps: Optional[int] = None,
    scale: Optional[float] = None,
    bias: Optional[int] = None,
    cap: Optional[int] = None,
    no_progress_enabled: Optional[bool] = None,
    no_progress_max_repeat_visits: Optional[int] = None,
    no_progress_max_stall_steps: Optional[int] = None,
) -> Dict[str, Any]:
    m = normalize_decision_steps_guard_mode(mode or DECISION_STEPS_GUARD_MODE)
    base = int(MAX_DECISION_STEPS_PER_EX if base_max_steps is None else base_max_steps)
    np_enabled = DECISION_NO_PROGRESS_GUARD_ENABLED if no_progress_enabled is None else bool(no_progress_enabled)
    np_repeat = (
        DECISION_NO_PROGRESS_MAX_REPEAT_VISITS
        if no_progress_max_repeat_visits is None
        else max(1, int(no_progress_max_repeat_visits))
    )
    np_stall = (
        DECISION_NO_PROGRESS_MAX_STALL_STEPS
        if no_progress_max_stall_steps is None
        else max(1, int(no_progress_max_stall_steps))
    )
    payload: Dict[str, Any] = {
        "max_decision_steps_per_ex": int(max(1, base)),
        "decision_steps_guard_mode": m,
        "decision_no_progress_guard_enabled": bool(np_enabled),
        "decision_no_progress_max_repeat_visits": int(np_repeat),
        "decision_no_progress_max_stall_steps": int(np_stall),
    }
    if m == "dynamic":
        payload["decision_steps_guard_scale"] = float(
            DECISION_STEPS_GUARD_SCALE if scale is None else max(0.0, float(scale))
        )
        payload["decision_steps_guard_bias"] = int(
            DECISION_STEPS_GUARD_BIAS if bias is None else max(0, int(bias))
        )
        payload["decision_steps_guard_cap"] = int(
            DECISION_STEPS_GUARD_CAP if cap is None else max(0, int(cap))
        )
    return payload


def current_decision_steps_guard_payload() -> Dict[str, Any]:
    return decision_steps_guard_payload_dict()


def guard_payload_from_cache_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    return decision_steps_guard_payload_dict(
        mode=str(payload.get("decision_steps_guard_mode", "fixed")),
        base_max_steps=int(payload.get("max_decision_steps_per_ex", MAX_DECISION_STEPS_PER_EX)),
        scale=float(payload.get("decision_steps_guard_scale", DECISION_STEPS_GUARD_SCALE)),
        bias=int(payload.get("decision_steps_guard_bias", DECISION_STEPS_GUARD_BIAS)),
        cap=int(payload.get("decision_steps_guard_cap", DECISION_STEPS_GUARD_CAP)),
        no_progress_enabled=parse_bool_like(
            payload.get("decision_no_progress_guard_enabled", DECISION_NO_PROGRESS_GUARD_ENABLED),
            default=DECISION_NO_PROGRESS_GUARD_ENABLED,
        ),
        no_progress_max_repeat_visits=int(
            payload.get("decision_no_progress_max_repeat_visits", DECISION_NO_PROGRESS_MAX_REPEAT_VISITS)
        ),
        no_progress_max_stall_steps=int(
            payload.get("decision_no_progress_max_stall_steps", DECISION_NO_PROGRESS_MAX_STALL_STEPS)
        ),
    )


def current_candidate_order_payload() -> Dict[str, Any]:
    return {
        "candidate_order_randomized": bool(CANDIDATE_ORDER_RANDOMIZE),
        "candidate_order_seed": int(CANDIDATE_ORDER_SEED),
    }


def trajectory_eval_protocol_payload() -> Dict[str, Any]:
    return {
        "dev_decision_eval_max_points": int(DEV_DECISION_EVAL_MAX_POINTS),
        "test_decision_eval_max_points": int(TEST_DECISION_EVAL_MAX_POINTS),
        "dev_traj_eval_max_examples": int(DEV_TRAJ_EVAL_MAX_EXAMPLES),
        "test_traj_eval_max_examples": int(TEST_TRAJ_EVAL_MAX_EXAMPLES),
        "eval_subset_seed": int(EVAL_SUBSET_SEED),
        "require_raw_eval_examples": bool(env_flag("REQUIRE_RAW_EVAL_EXAMPLES", default=True)),
        "traj_require_gold_replay": bool(TRAJ_REQUIRE_GOLD_REPLAY),
        "traj_beam_size": int(TRAJ_BEAM_SIZE),
        "traj_decode_max_steps": int(TRAJ_DECODE_MAX_STEPS),
        "traj_decode_emergency_max_steps": int(TRAJ_DECODE_EMERGENCY_MAX_STEPS),
        "traj_decode_oracle_margin": int(TRAJ_DECODE_ORACLE_MARGIN),
        "decode_progress_bonus_scale": float(DECODE_PROGRESS_BONUS_SCALE),
        "decode_close_action_bonus": float(DECODE_CLOSE_ACTION_BONUS),
        "decode_finish_action_bonus": float(DECODE_FINISH_ACTION_BONUS),
        "decode_well_formed_bonus": float(DECODE_WELL_FORMED_BONUS),
        "decode_backtracking_enabled": bool(BacktrackCFG.enabled),
        "decode_backtrack_allow_forward": bool(BacktrackCFG.allow_forward),
        "decode_backtrack_allow_lambda": bool(BacktrackCFG.allow_lambda),
        "decode_backtrack_branch_width": int(BacktrackCFG.branch_width),
        "decode_backtrack_max_total": int(BacktrackCFG.max_backtracks_total),
        "decode_backtrack_max_retries_per_state": int(BacktrackCFG.max_retries_per_state),
        "decode_backtrack_forward_penalty": float(BacktrackCFG.forward_penalty),
        "decode_backtrack_lambda_penalty": float(BacktrackCFG.lambda_penalty),
    }


def candidate_order_payload_from_cache_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "candidate_order_randomized": bool(payload.get("candidate_order_randomized", False)),
        "candidate_order_seed": int(payload.get("candidate_order_seed", -1)),
    }


def normalize_symbolic_candidate_cap(value: Any, *, default: int) -> int:
    try:
        cap = int(value)
    except Exception:
        cap = int(default)
    if cap <= 0:
        return 0
    return max(2, int(cap))


def candidate_cap_for_split(split_name: str) -> int:
    split = str(split_name or "").strip().lower()
    if split.startswith("train"):
        return int(MAX_SYMBOLIC_CANDIDATES_TRAIN)
    return int(MAX_SYMBOLIC_CANDIDATES_EVAL)


def symbolic_candidate_cache_payload() -> Dict[str, Any]:
    return {
        "max_symbolic_candidates": int(MAX_SYMBOLIC_CANDIDATES_TRAIN),
        "max_symbolic_candidates_train": int(MAX_SYMBOLIC_CANDIDATES_TRAIN),
        "max_symbolic_candidates_eval": int(MAX_SYMBOLIC_CANDIDATES_EVAL),
    }


def symbolic_candidate_payload_from_cache_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    train_default = int(payload.get("max_symbolic_candidates", MAX_SYMBOLIC_CANDIDATES_TRAIN))
    eval_default = int(payload.get("max_symbolic_candidates_eval", MAX_SYMBOLIC_CANDIDATES_EVAL))
    train_cap = normalize_symbolic_candidate_cap(
        payload.get("max_symbolic_candidates_train", train_default),
        default=MAX_SYMBOLIC_CANDIDATES_TRAIN,
    )
    eval_cap = normalize_symbolic_candidate_cap(
        payload.get("max_symbolic_candidates_eval", eval_default),
        default=MAX_SYMBOLIC_CANDIDATES_EVAL,
    )
    return {
        "max_symbolic_candidates": int(train_cap),
        "max_symbolic_candidates_train": int(train_cap),
        "max_symbolic_candidates_eval": int(eval_cap),
    }


def ensure_shared_cache_payload_compatible(payload: Dict[str, Any], *, shared_cache_key: str = "") -> None:
    cache_key = str(shared_cache_key or "").strip()
    key_msg = f" key={cache_key}" if cache_key else ""
    schema = str(payload.get("schema", "")).strip()
    if schema != SHARED_POINT_DATASET_CACHE_SCHEMA:
        raise ValueError(
            f"[SHARED-CACHE]{key_msg} schema mismatch: {schema!r} != "
            f"{SHARED_POINT_DATASET_CACHE_SCHEMA!r}"
        )

    want_candidate_payload = current_candidate_order_payload()
    cache_candidate_payload = candidate_order_payload_from_cache_payload(payload)
    if cache_candidate_payload != want_candidate_payload:
        raise ValueError(
            f"[SHARED-CACHE]{key_msg} candidate-order mismatch: "
            f"{cache_candidate_payload} != {want_candidate_payload}"
        )

    want_cap_payload = symbolic_candidate_cache_payload()
    cache_cap_payload = symbolic_candidate_payload_from_cache_payload(payload)
    if cache_cap_payload != want_cap_payload:
        raise ValueError(
            f"[SHARED-CACHE]{key_msg} symbolic-candidate cap mismatch: "
            f"{cache_cap_payload} != {want_cap_payload}"
        )


def resolve_decision_steps_guard_limit(oracle_trace_len: int) -> Optional[int]:
    cfg = current_decision_steps_guard_payload()
    mode = str(cfg.get("decision_steps_guard_mode", "fixed"))
    base_limit = int(cfg.get("max_decision_steps_per_ex", MAX_DECISION_STEPS_PER_EX))
    if mode == "none":
        return None
    if mode == "dynamic":
        trace_len = max(0, int(oracle_trace_len))
        scale = float(cfg.get("decision_steps_guard_scale", DECISION_STEPS_GUARD_SCALE))
        bias = int(cfg.get("decision_steps_guard_bias", DECISION_STEPS_GUARD_BIAS))
        cap = int(cfg.get("decision_steps_guard_cap", DECISION_STEPS_GUARD_CAP))
        dynamic_limit = max(base_limit, int(round(trace_len * scale)) + bias)
        if cap > 0:
            dynamic_limit = min(dynamic_limit, cap)
        return max(1, int(dynamic_limit))
    return max(1, int(base_limit))


def sha256_hex(data: bytes) -> str:
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


def file_sha256_hex(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _cache_key(payload: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def build_sft_dataset_cache_key(
    dataset: str,
    provider_name: str,
    training_bytes: bytes,
    dev_bytes: bytes,
    test_bytes: bytes,
    max_examples: int = 0,
) -> Tuple[str, Dict[str, Any]]:
    payload = {
        "schema": SFT_DATASET_CACHE_SCHEMA,
        "dataset": str(dataset),
        "provider_name": str(provider_name),
        "max_examples": int(max_examples),
        "train_sha256": sha256_hex(training_bytes),
        "dev_sha256": sha256_hex(dev_bytes),
        "test_sha256": sha256_hex(test_bytes),
        "base_model": str(BASE_MODEL),
        "max_len": int(MAX_LEN),
    }
    payload.update(symbolic_candidate_cache_payload())
    payload.update(current_decision_steps_guard_payload())
    payload.update(current_candidate_order_payload())
    return _cache_key(payload), payload


def sft_dataset_cache_dir(cache_key: str) -> str:
    return os.path.join(DATASET_CACHE_ROOT, "sft", cache_key)


def sft_dataset_cache_split_path(cache_dir: str, split_name: str) -> str:
    return os.path.join(cache_dir, f"{split_name}.jsonl")


def sft_dataset_resume_state_path(cache_dir: str, split_name: str) -> str:
    return os.path.join(cache_dir, f"{split_name}.resume.json")


def build_shared_point_dataset_cache_key(
    dataset: str,
    provider_name: str,
    training_bytes: bytes,
    dev_bytes: bytes,
    test_bytes: bytes,
    max_examples: int = 0,
) -> Tuple[str, Dict[str, Any]]:
    return build_shared_point_dataset_cache_key_from_hashes(
        dataset=dataset,
        provider_name=provider_name,
        train_sha256=sha256_hex(training_bytes),
        dev_sha256=sha256_hex(dev_bytes),
        test_sha256=sha256_hex(test_bytes),
        max_examples=max_examples,
    )


def build_shared_point_dataset_cache_key_from_hashes(
    dataset: str,
    provider_name: str,
    train_sha256: str,
    dev_sha256: str,
    test_sha256: str,
    max_examples: int = 0,
) -> Tuple[str, Dict[str, Any]]:
    payload = {
        "schema": SHARED_POINT_DATASET_CACHE_SCHEMA,
        "dataset": str(dataset),
        "provider_name": str(provider_name),
        "max_examples": int(max_examples),
        "train_sha256": str(train_sha256),
        "dev_sha256": str(dev_sha256),
        "test_sha256": str(test_sha256),
    }
    payload.update(symbolic_candidate_cache_payload())
    payload.update(current_decision_steps_guard_payload())
    payload.update(current_candidate_order_payload())
    return _cache_key(payload), payload


def shared_point_dataset_cache_dir(cache_key: str) -> str:
    return os.path.join(DATASET_CACHE_ROOT, "shared_points", cache_key)


def shared_point_dataset_cache_split_path(cache_dir: str, split_name: str) -> str:
    return os.path.join(cache_dir, f"{split_name}_points.jsonl")


def shared_point_dataset_resume_state_path(cache_dir: str, split_name: str) -> str:
    return os.path.join(cache_dir, f"{split_name}_points.resume.json")


def build_grpo_dataset_cache_key(
    dataset: str,
    provider_name: str,
    training_bytes: bytes,
    dev_bytes: bytes,
    test_bytes: bytes,
    max_examples: int = 0,
) -> Tuple[str, Dict[str, Any]]:
    payload = {
        "schema": GRPO_DATASET_CACHE_SCHEMA,
        "dataset": str(dataset),
        "provider_name": str(provider_name),
        "max_examples": int(max_examples),
        "train_sha256": sha256_hex(training_bytes),
        "dev_sha256": sha256_hex(dev_bytes),
        "test_sha256": sha256_hex(test_bytes),
        "base_model": str(BASE_MODEL),
        "max_len": int(MAX_LEN),
    }
    payload.update(symbolic_candidate_cache_payload())
    payload.update(current_decision_steps_guard_payload())
    payload.update(current_candidate_order_payload())
    return _cache_key(payload), payload


def grpo_dataset_cache_dir(cache_key: str) -> str:
    return os.path.join(DATASET_CACHE_ROOT, "grpo", cache_key)


def grpo_dataset_cache_points_path(cache_dir: str) -> str:
    return os.path.join(cache_dir, "train_points.jsonl")


def grpo_dataset_resume_state_path(cache_dir: str) -> str:
    return os.path.join(cache_dir, "train_points.resume.json")


def build_sft_dataset_cache_key_from_shared_payload(shared_payload: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    guard_payload = guard_payload_from_cache_payload(shared_payload)
    payload = {
        "schema": SFT_DATASET_CACHE_SCHEMA,
        "dataset": str(shared_payload.get("dataset", "")),
        "provider_name": str(shared_payload.get("provider_name", "")),
        "max_examples": int(shared_payload.get("max_examples", 0)),
        "train_sha256": str(shared_payload.get("train_sha256", "")),
        "dev_sha256": str(shared_payload.get("dev_sha256", "")),
        "test_sha256": str(shared_payload.get("test_sha256", "")),
        "base_model": str(BASE_MODEL),
        "max_len": int(MAX_LEN),
    }
    payload.update(symbolic_candidate_payload_from_cache_payload(shared_payload))
    payload.update(guard_payload)
    payload.update(candidate_order_payload_from_cache_payload(shared_payload))
    return _cache_key(payload), payload


def build_grpo_dataset_cache_key_from_shared_payload(shared_payload: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    guard_payload = guard_payload_from_cache_payload(shared_payload)
    payload = {
        "schema": GRPO_DATASET_CACHE_SCHEMA,
        "dataset": str(shared_payload.get("dataset", "")),
        "provider_name": str(shared_payload.get("provider_name", "")),
        "max_examples": int(shared_payload.get("max_examples", 0)),
        "train_sha256": str(shared_payload.get("train_sha256", "")),
        "dev_sha256": str(shared_payload.get("dev_sha256", "")),
        "test_sha256": str(shared_payload.get("test_sha256", "")),
        "base_model": str(BASE_MODEL),
        "max_len": int(MAX_LEN),
    }
    payload.update(symbolic_candidate_payload_from_cache_payload(shared_payload))
    payload.update(guard_payload)
    payload.update(candidate_order_payload_from_cache_payload(shared_payload))
    return _cache_key(payload), payload


def assert_requested_shared_cache_key_matches(requested_key: str, actual_key: str, *, context: str) -> None:
    requested = str(requested_key or "").strip()
    actual = str(actual_key or "").strip()
    if requested and requested != actual:
        raise RuntimeError(
            f"[{context}] requested shared cache key {requested!r} does not match "
            f"the cache key produced/selected by the current data and config: {actual!r}."
        )

