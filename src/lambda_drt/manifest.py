from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import re
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import (
    BASE_MODEL,
    LOCAL_RUNTIME_ROOT,
    PROJECT_ROOT,
    RUN_NAMESPACE,
    SEED,
    SEQ_CKPT_ROOT,
)


def json_safe_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    item = getattr(value, "item", None)
    if callable(item) and str(value.__class__.__module__).startswith("numpy"):
        try:
            return item()
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(k): json_safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe_value(v) for v in value]
    return str(value)


def read_json_file(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            return dict(obj)
    except Exception:
        pass
    return {}


def write_json_file(path: str, payload: Dict[str, Any]) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
    os.replace(tmp_path, path)


def upsert_json_file(path: str, **fields: Any) -> Dict[str, Any]:
    cur = read_json_file(path)
    cur.update({str(k): json_safe_value(v) for k, v in fields.items()})
    write_json_file(path, cur)
    return cur


def write_jsonl_rows(path: str, rows: List[Dict[str, Any]]) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        for row in rows:
            json.dump({str(k): json_safe_value(v) for k, v in row.items()}, f, ensure_ascii=False)
            f.write("\n")
    os.replace(tmp_path, path)


def git_info(project_dir: Optional[str] = None) -> Dict[str, Any]:
    cwd = project_dir or str(PROJECT_ROOT)

    def _run(args: List[str]) -> str:
        try:
            out = subprocess.check_output(args, cwd=cwd, stderr=subprocess.DEVNULL, text=True)
            return str(out).strip()
        except Exception:
            return ""

    commit = _run(["git", "rev-parse", "HEAD"])
    short = _run(["git", "rev-parse", "--short", "HEAD"])
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    status = _run(["git", "status", "--porcelain"])
    return {
        "commit": commit,
        "short_commit": short,
        "branch": branch,
        "dirty": bool(status.strip()),
    }


def package_versions(names: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for name in names:
        try:
            out[name] = str(importlib.metadata.version(name))
        except Exception:
            out[name] = ""
    return out


def safe_name_part(text: Any, default: str = "run") -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text or "").strip())
    s = s.strip("._-")
    return s or default


def make_run_dir(root: str, prefix: str) -> str:
    tag = safe_name_part(os.environ.get("EXPERIMENT_TAG", ""), default="")
    seed_part = f"seed{int(SEED)}"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    bits = [str(prefix), seed_part]
    if tag:
        bits.append(tag)
    bits.append(stamp)
    run_dir = os.path.join(root, "_".join(bits))
    suffix = 1
    base = run_dir
    while os.path.exists(run_dir):
        suffix += 1
        run_dir = f"{base}_{suffix}"
    return run_dir


def resolve_recorded_artifact_path(path_text: str, anchor_dir: str = "") -> str:
    raw = str(path_text or "").strip()
    if not raw:
        return raw
    if os.path.exists(raw):
        return raw
    parts = Path(raw).parts
    try:
        idx = len(parts) - 1 - list(reversed(parts)).index(RUN_NAMESPACE)
    except ValueError:
        return raw
    suffix = parts[idx + 1 :]
    if not suffix:
        return raw
    candidates: List[str] = []
    anchor = os.path.abspath(str(anchor_dir or ""))
    if anchor:
        cur = anchor
        for _ in range(8):
            if os.path.basename(cur) == RUN_NAMESPACE:
                candidates.append(os.path.join(cur, *suffix))
                break
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    candidates.append(os.path.join(SEQ_CKPT_ROOT, *suffix))
    for cand in candidates:
        if os.path.exists(cand):
            return cand
    return raw


def write_run_manifest(run_dir: str, stage: str, **fields: Any) -> Dict[str, Any]:
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "run_manifest.json")
    base = {
        "updated_at": datetime.now().isoformat(),
        "stage": str(stage),
        "run_dir": str(run_dir),
        "run_name": str(os.path.basename(run_dir)),
        "experiment_tag": str(os.environ.get("EXPERIMENT_TAG", "")),
        "seed": int(SEED),
        "base_model": str(BASE_MODEL),
        "hostname": str(socket.gethostname()),
        "platform": str(platform.platform()),
        "python_version": str(sys.version.split()[0]),
        "runtime": "local",
        "local_runtime_root": LOCAL_RUNTIME_ROOT,
        "git": git_info(),
        "package_versions": package_versions(
            ["torch", "transformers", "datasets", "peft", "accelerate", "numpy", "pandas", "scikit-learn"]
        ),
    }
    base.update({str(k): json_safe_value(v) for k, v in fields.items()})
    return upsert_json_file(path, **base)


def write_data_manifest(run_dir: str, **fields: Any) -> Dict[str, Any]:
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "data_manifest.json")
    base = {
        "updated_at": datetime.now().isoformat(),
        "dataset": str(fields.get("dataset", "")),
    }
    base.update({str(k): json_safe_value(v) for k, v in fields.items()})
    return upsert_json_file(path, **base)


def write_compute_summary(run_dir: str, **fields: Any) -> Dict[str, Any]:
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "compute_summary.json")
    base = {
        "updated_at": datetime.now().isoformat(),
        "seed": int(SEED),
    }
    base.update({str(k): json_safe_value(v) for k, v in fields.items()})
    return upsert_json_file(path, **base)


def run_experiment_group(stage: str, run_manifest: Dict[str, Any], compute_summary: Dict[str, Any]) -> str:
    explicit = str(run_manifest.get("experiment_tag", compute_summary.get("experiment_tag", "")) or "").strip()
    if explicit:
        if explicit.startswith("sft_seed"):
            return "sft"
        if explicit.startswith("grpo_seed") and explicit.endswith("_main"):
            return "grpo_main"
        return explicit
    if str(stage) != "grpo":
        return "sft"
    merged = {**run_manifest, **compute_summary}
    try:
        sem = float(merged.get("semantic_coef", 0.35))
        bt = float(merged.get("backtrack_coef", 0.25))
        anchor = float(merged.get("sft_anchor_coef", 0.05))
        train_cap = int(merged.get("max_symbolic_candidates_train", 8))
        eval_cap = int(merged.get("max_symbolic_candidates_eval", train_cap))
    except Exception:
        return "grpo_main"
    cand_order_raw = merged.get("candidate_order_randomized", True)
    cand_order = cand_order_raw if isinstance(cand_order_raw, bool) else str(cand_order_raw).strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }
    if sem == 0.0:
        return "grpo_ablate_semantic_reward"
    if bt == 0.0:
        return "grpo_ablate_backtrack_reward"
    if anchor == 0.0:
        return "grpo_ablate_sft_anchor"
    if not bool(cand_order):
        return "grpo_ablate_candidate_order"
    if train_cap != eval_cap:
        return "grpo_ablate_eval_candidate_cap"
    return "grpo_main"


def run_protocol_fingerprint(stage: str, run_manifest: Dict[str, Any], compute_summary: Dict[str, Any]) -> Dict[str, Any]:
    keys = [
        "stage",
        "dataset",
        "shared_cache_key",
        "sft_cache_key",
        "grpo_cache_key",
        "base_model",
        "max_len",
        "candidate_order_randomized",
        "max_symbolic_candidates_train",
        "max_symbolic_candidates_eval",
        "max_symbolic_candidates_infer",
        "dev_decision_eval_max_points",
        "test_decision_eval_max_points",
        "dev_traj_eval_max_examples",
        "test_traj_eval_max_examples",
        "eval_subset_seed",
        "require_raw_eval_examples",
        "traj_require_gold_replay",
        "traj_beam_size",
        "traj_decode_max_steps",
        "traj_decode_emergency_max_steps",
        "traj_decode_oracle_margin",
        "decode_progress_bonus_scale",
        "decode_close_action_bonus",
        "decode_finish_action_bonus",
        "decode_well_formed_bonus",
        "decode_backtracking_enabled",
        "decode_backtrack_allow_forward",
        "decode_backtrack_allow_lambda",
        "decode_backtrack_branch_width",
        "decode_backtrack_max_total",
        "decode_backtrack_max_retries_per_state",
        "decode_backtrack_forward_penalty",
        "decode_backtrack_lambda_penalty",
        "update_mode",
        "semantic_coef",
        "backtrack_coef",
        "sft_anchor_coef",
        "conf_coef",
        "entropy_coef",
        "effective_kl_coef",
        "configured_kl_coef",
        "backtrack_forward_cost",
        "backtrack_lambda_cost",
        "epochs",
        "batch_size",
        "group_size",
        "grad_accum",
        "eval_batch",
        "lr",
    ]
    merged = {**run_manifest, **compute_summary}
    out: Dict[str, Any] = {"stage": str(stage)}
    for key in keys:
        if key in merged:
            out[key] = json_safe_value(merged.get(key))
    return out


def _metric_summary(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    mean = float(sum(values) / max(1, len(values)))
    if len(values) > 1:
        var = sum((x - mean) ** 2 for x in values) / max(1, len(values) - 1)
        std = float(var ** 0.5)
    else:
        std = 0.0
    return {
        "mean": mean,
        "std": std,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def write_multi_seed_summary(
    *,
    run_dir: str,
    stage_root: str,
    stage: str,
    primary_metric_key: str,
) -> Dict[str, Any]:
    runs: List[Dict[str, Any]] = []
    current_manifest = read_json_file(os.path.join(run_dir, "run_manifest.json"))
    current_compute = read_json_file(os.path.join(run_dir, "compute_summary.json"))
    current_group = run_experiment_group(stage, current_manifest, current_compute)
    try:
        cand_dirs = [d for d in os.listdir(stage_root) if os.path.isdir(os.path.join(stage_root, d))]
    except Exception:
        cand_dirs = []

    for name in sorted(cand_dirs):
        cur = os.path.join(stage_root, name)
        run_manifest = read_json_file(os.path.join(cur, "run_manifest.json"))
        compute_summary = read_json_file(os.path.join(cur, "compute_summary.json"))
        status = read_json_file(os.path.join(cur, "status.json"))
        if not run_manifest or not compute_summary:
            continue
        if str(status.get("stage", "")).strip().lower() != "done":
            continue
        best_dir = str(compute_summary.get("best_dir", run_manifest.get("best_dir", "")) or "")
        best_dir = resolve_recorded_artifact_path(best_dir, cur)
        if not best_dir or not os.path.exists(best_dir):
            continue
        group = run_experiment_group(stage, run_manifest, compute_summary)
        if group != current_group:
            continue
        metric = compute_summary.get(primary_metric_key)
        try:
            metric_val = float(metric)
        except Exception:
            continue
        runs.append(
            {
                "run_name": str(run_manifest.get("run_name", name)),
                "run_dir": str(cur),
                "seed": int(run_manifest.get("seed", SEED)),
                "experiment_group": group,
                "shared_cache_key": str(compute_summary.get("shared_cache_key", run_manifest.get("shared_cache_key", ""))),
                "protocol": run_protocol_fingerprint(stage, run_manifest, compute_summary),
                "metric": metric_val,
                "duration_sec": float(compute_summary.get("duration_sec", 0.0) or 0.0),
                "updated_at": str(compute_summary.get("updated_at", "")),
            }
        )

    latest_by_seed: Dict[int, Dict[str, Any]] = {}
    for run in runs:
        seed = int(run.get("seed", SEED))
        old = latest_by_seed.get(seed)
        if old is None or str(run.get("updated_at", "")) >= str(old.get("updated_at", "")):
            latest_by_seed[seed] = run
    seed_runs = [latest_by_seed[k] for k in sorted(latest_by_seed)]
    valid_metrics = [float(r["metric"]) for r in seed_runs if r.get("metric") is not None]
    seeds = sorted(latest_by_seed)
    metric_summary = _metric_summary(valid_metrics)

    summary = {
        "updated_at": datetime.now().isoformat(),
        "stage": str(stage),
        "experiment_group": current_group,
        "primary_metric_key": str(primary_metric_key),
        "num_runs": int(len(seed_runs)),
        "num_total_runs": int(len(runs)),
        "num_runs_with_metric": int(len(valid_metrics)),
        "seed_list": seeds,
        "primary_metric_mean": metric_summary["mean"],
        "primary_metric_std": metric_summary["std"],
        "primary_metric_min": metric_summary["min"],
        "primary_metric_max": metric_summary["max"],
        "shared_cache_keys": sorted(
            {
                str(r.get("shared_cache_key", ""))
                for r in seed_runs
                if str(r.get("shared_cache_key", ""))
            }
        ),
        "protocols": [seed_runs[0].get("protocol", {}) if seed_runs else {}],
        "protocol_mismatch_runs": [
            {
                "run_dir": str(r.get("run_dir", "")),
                "seed": int(r.get("seed", SEED)),
                "protocol": r.get("protocol", {}),
            }
            for r in seed_runs
            if seed_runs and r.get("protocol", {}) != seed_runs[0].get("protocol", {})
        ],
        "runs": seed_runs,
        "all_runs": runs,
    }
    write_json_file(os.path.join(run_dir, "multi_seed_summary.json"), summary)
    write_json_file(os.path.join(stage_root, "multi_seed_summary.latest.json"), summary)
    return summary
