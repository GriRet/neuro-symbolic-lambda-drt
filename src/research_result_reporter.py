#!/usr/bin/env python3
"""Aggregate lambda-DRT paper-run outputs into JSON and Markdown reports."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


PRIMARY_METRICS = [
    "test_top1_accuracy",
    "test_macro_f1",
    "test_kind_top1_accuracy",
    "test_trajectory_accuracy",
    "test_semantic_equivalence_accuracy",
    "test_semantic_signature_f1",
    "test_well_formedness_rate",
    "test_gold_replay_success_rate",
    "test_decode_complete_rate",
]

SFT_EXPECTED_CONFIG = {
    "epochs": 4,
    "batch_size": 8,
    "lr": 1e-5,
    "grad_accum": 8,
    "eval_batch": 8,
    "candidate_order_randomized": True,
    "max_symbolic_candidates_train": 8,
    "max_symbolic_candidates_eval": 8,
}

GRPO_MAIN_EXPECTED_CONFIG = {
    "update_mode": "expectation",
    "epochs": 5,
    "group_size": 4,
    "lr": 5e-6,
    "effective_kl_coef": 0.0,
    "configured_kl_coef": 0.0,
    "semantic_coef": 0.35,
    "backtrack_coef": 0.25,
    "sft_anchor_coef": 0.05,
    "conf_coef": 0.1,
    "entropy_coef": 0.005,
    "backtrack_forward_cost": 1.0,
    "backtrack_lambda_cost": 0.6,
    "candidate_order_randomized": True,
    "max_symbolic_candidates_train": 8,
    "max_symbolic_candidates_eval": 8,
}

EXPECTED_GRPO_CONFIGS = {
    "grpo_main": dict(GRPO_MAIN_EXPECTED_CONFIG),
    "grpo_ablate_semantic_reward": {**GRPO_MAIN_EXPECTED_CONFIG, "semantic_coef": 0.0},
    "grpo_ablate_backtrack_reward": {**GRPO_MAIN_EXPECTED_CONFIG, "backtrack_coef": 0.0},
    "grpo_ablate_sft_anchor": {**GRPO_MAIN_EXPECTED_CONFIG, "sft_anchor_coef": 0.0},
    "grpo_ablate_candidate_order": {**GRPO_MAIN_EXPECTED_CONFIG, "candidate_order_randomized": False},
    "grpo_ablate_eval_candidate_cap": {
        **GRPO_MAIN_EXPECTED_CONFIG,
        "max_symbolic_candidates_train": 8,
        "max_symbolic_candidates_eval": 16,
    },
}


def expected_config_for_tag(stage: str, tag: str) -> Dict[str, Any]:
    if str(stage) == "sft":
        if str(tag) == "sft":
            return dict(SFT_EXPECTED_CONFIG)
        if str(tag).startswith("sft_ref_grpo_ablate_candidate_order_"):
            return {**SFT_EXPECTED_CONFIG, "candidate_order_randomized": False}
        if str(tag).startswith("sft_ref_grpo_ablate_eval_candidate_cap_"):
            return {**SFT_EXPECTED_CONFIG, "max_symbolic_candidates_train": 8, "max_symbolic_candidates_eval": 16}
    if str(stage) == "grpo":
        return dict(EXPECTED_GRPO_CONFIGS.get(str(tag), {}))
    return {}


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception as exc:
        raise ValueError(f"Failed to parse JSON object from {path}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(obj).__name__}")
    return obj


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
    tmp_path.replace(path)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)


def resolve_recorded_artifact_path(path_text: str, root: Path) -> Path:
    """
    Resolve artifact paths recorded inside Docker or another checkout.

    Training may write absolute paths such as
    /workspace/artifacts/lambda_drt_runtime/cache/lambda_DRT/...
    while the reporter is later run from a host checkout. If the literal path is
    missing, remap the suffix below lambda_DRT onto the reporter's root.
    """
    path = Path(str(path_text or ""))
    if path.exists():
        return path
    parts = path.parts
    try:
        idx = len(parts) - 1 - list(reversed(parts)).index("lambda_DRT")
    except ValueError:
        return path
    suffix = parts[idx + 1 :]
    if not suffix:
        return path
    remapped = root.joinpath(*suffix)
    return remapped if remapped.exists() else path


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno} is not a JSON object")
            yield obj


def mean_std(vals: Sequence[float]) -> Dict[str, float]:
    clean = [float(v) for v in vals if math.isfinite(float(v))]
    if not clean:
        return {"n": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    mean = sum(clean) / len(clean)
    denom = max(1, len(clean) - 1)
    var = sum((x - mean) ** 2 for x in clean) / denom
    return {
        "n": len(clean),
        "mean": mean,
        "std": var ** 0.5,
        "min": min(clean),
        "max": max(clean),
    }


def safe_float(obj: Dict[str, Any], key: str) -> Optional[float]:
    try:
        val = float(obj.get(key))
    except Exception:
        return None
    return val if math.isfinite(val) else None


def _float_config(run_manifest: Dict[str, Any], compute: Dict[str, Any], key: str, default: float) -> float:
    raw = run_manifest.get(key, compute.get(key, default))
    try:
        return float(raw)
    except Exception:
        return float(default)


def _bool_config(run_manifest: Dict[str, Any], compute: Dict[str, Any], key: str, default: bool) -> bool:
    raw = run_manifest.get(key, compute.get(key, default))
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}


def _int_config(run_manifest: Dict[str, Any], compute: Dict[str, Any], key: str, default: int) -> int:
    raw = run_manifest.get(key, compute.get(key, default))
    try:
        return int(raw)
    except Exception:
        return int(default)


def _str_config(run_manifest: Dict[str, Any], compute: Dict[str, Any], key: str, default: str) -> str:
    return str(run_manifest.get(key, compute.get(key, default)) or "").strip()


def _close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= float(tol)


def experiment_tag(stage: str, run_manifest: Dict[str, Any], compute: Dict[str, Any]) -> str:
    explicit = str(run_manifest.get("experiment_tag", compute.get("experiment_tag", "")) or "").strip()
    if explicit:
        if explicit.startswith("sft_seed"):
            return "sft"
        if explicit.startswith("grpo_seed") and explicit.endswith("_main"):
            return "grpo_main"
        return explicit
    if stage != "grpo":
        return "sft"
    sem = _float_config(run_manifest, compute, "semantic_coef", 0.35)
    bt = _float_config(run_manifest, compute, "backtrack_coef", 0.25)
    anchor = _float_config(run_manifest, compute, "sft_anchor_coef", 0.05)
    cand_order = _bool_config(run_manifest, compute, "candidate_order_randomized", True)
    train_cap = _int_config(run_manifest, compute, "max_symbolic_candidates_train", 8)
    eval_cap = _int_config(run_manifest, compute, "max_symbolic_candidates_eval", train_cap)
    if sem == 0.0:
        return "grpo_ablate_semantic_reward"
    if bt == 0.0:
        return "grpo_ablate_backtrack_reward"
    if anchor == 0.0:
        return "grpo_ablate_sft_anchor"
    if not cand_order:
        return "grpo_ablate_candidate_order"
    if train_cap != eval_cap:
        return "grpo_ablate_eval_candidate_cap"
    return "grpo_main"


def config_mismatches(stage: str, tag: str, run_manifest: Dict[str, Any], compute: Dict[str, Any]) -> List[str]:
    expected = expected_config_for_tag(stage, tag)
    if not expected:
        return []
    mismatches: List[str] = []
    for key, want in expected.items():
        if isinstance(want, bool):
            got = _bool_config(run_manifest, compute, key, not want)
            if bool(got) != bool(want):
                mismatches.append(f"{key}={got!r} expected {want!r}")
        elif isinstance(want, int):
            got_i = _int_config(run_manifest, compute, key, -999999)
            if int(got_i) != int(want):
                mismatches.append(f"{key}={got_i!r} expected {want!r}")
        elif isinstance(want, str):
            got_s = _str_config(run_manifest, compute, key, "")
            if got_s != str(want):
                mismatches.append(f"{key}={got_s!r} expected {want!r}")
        else:
            got_f = _float_config(run_manifest, compute, key, float("nan"))
            if not math.isfinite(got_f) or not _close(got_f, float(want)):
                mismatches.append(f"{key}={got_f!r} expected {want!r}")
    return mismatches


def protocol_fingerprint(stage: str, run_manifest: Dict[str, Any], compute: Dict[str, Any]) -> Dict[str, Any]:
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
    merged = {**run_manifest, **compute}
    out: Dict[str, Any] = {"stage": str(stage)}
    for key in keys:
        if key in merged:
            out[key] = merged.get(key)
    return out


def collect_runs(root: Path) -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    for stage in ("sft", "grpo"):
        stage_root = root / stage
        if not stage_root.exists():
            continue
        for run_dir in sorted(p for p in stage_root.iterdir() if p.is_dir()):
            manifest = read_json(run_dir / "run_manifest.json")
            compute = read_json(run_dir / "compute_summary.json")
            status = read_json(run_dir / "status.json")
            if not compute:
                continue
            if str(status.get("stage", "")).strip().lower() != "done":
                continue
            best_dir = str(compute.get("best_dir", manifest.get("best_dir", "")) or "")
            if not best_dir:
                continue
            best_path = resolve_recorded_artifact_path(best_dir, root)
            if not best_path.exists():
                continue
            metrics = {key: safe_float(compute, key) for key in PRIMARY_METRICS}
            if not any(value is not None for value in metrics.values()):
                continue
            tag = experiment_tag(stage, manifest, compute)
            mismatches = config_mismatches(stage, tag, manifest, compute)
            run = {
                "stage": stage,
                "tag": tag,
                "run_dir": str(run_dir),
                "run_name": str(manifest.get("run_name", run_dir.name)),
                "seed": int(manifest.get("seed", compute.get("seed", 42)) or 42),
                "shared_cache_key": str(compute.get("shared_cache_key", manifest.get("shared_cache_key", ""))),
                "updated_at": str(compute.get("updated_at", manifest.get("updated_at", ""))),
                "duration_sec": float(compute.get("duration_sec", 0.0) or 0.0),
                "best_dir": str(best_path),
                "metrics": metrics,
                "config_mismatches": mismatches,
                "protocol": protocol_fingerprint(stage, manifest, compute),
            }
            runs.append(run)
    return runs


def summarize_runs(runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_tag: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for run in runs:
        by_tag[str(run.get("tag", ""))].append(dict(run))

    summary: Dict[str, Any] = {}
    for tag, tag_runs in sorted(by_tag.items()):
        latest_by_seed: Dict[int, Dict[str, Any]] = {}
        for run in tag_runs:
            seed = int(run.get("seed", 42))
            old = latest_by_seed.get(seed)
            if old is None or str(run.get("updated_at", "")) >= str(old.get("updated_at", "")):
                latest_by_seed[seed] = run
        seed_runs = [latest_by_seed[k] for k in sorted(latest_by_seed)]
        metric_summary = {}
        for key in PRIMARY_METRICS:
            vals = [
                float((r.get("metrics") or {}).get(key))
                for r in seed_runs
                if (r.get("metrics") or {}).get(key) is not None
            ]
            metric_summary[key] = mean_std(vals)
        summary[tag] = {
            "num_runs": len(seed_runs),
            "num_total_runs": len(tag_runs),
            "seeds": sorted(latest_by_seed),
            "config_mismatch_runs": [
                {
                    "run_dir": str(r.get("run_dir", "")),
                    "seed": int(r.get("seed", 42)),
                    "mismatches": list(r.get("config_mismatches", []) or []),
                }
                for r in seed_runs
                if r.get("config_mismatches")
            ],
            "shared_cache_keys": sorted(
                {
                    str(r.get("shared_cache_key", ""))
                    for r in seed_runs
                    if str(r.get("shared_cache_key", ""))
                }
            ),
            "protocols": [
                seed_runs[0].get("protocol", {}) if seed_runs else {}
            ],
            "protocol_mismatch_runs": [
                {
                    "run_dir": str(r.get("run_dir", "")),
                    "seed": int(r.get("seed", 42)),
                    "protocol": r.get("protocol", {}),
                }
                for r in seed_runs
                if seed_runs and r.get("protocol", {}) != seed_runs[0].get("protocol", {})
            ],
            "metrics": metric_summary,
            "runs": seed_runs,
            "all_runs": tag_runs,
        }
    return summary


def prediction_error_analysis(paths: Sequence[Path]) -> Dict[str, Any]:
    rows = []
    for path in paths:
        rows.extend(iter_jsonl(path))
    if not rows:
        return {"num_rows": 0}

    def _bucket_candidates(n: int) -> str:
        if n <= 2:
            return "k<=2"
        if n <= 4:
            return "3<=k<=4"
        if n <= 8:
            return "5<=k<=8"
        return "k>8"

    buckets: Dict[str, List[float]] = defaultdict(list)
    kind_buckets: Dict[str, List[float]] = defaultdict(list)
    family_buckets: Dict[str, List[float]] = defaultdict(list)
    margin_misses: List[float] = []
    confusion: Counter[Tuple[str, str]] = Counter()
    for row in rows:
        hit = 1.0 if bool(row.get("top1_hit", False)) else 0.0
        buckets[_bucket_candidates(int(row.get("num_candidates", 0) or 0))].append(hit)
        pred_kind = str(row.get("pred_kind", ""))
        pred_family = str(row.get("pred_family", ""))
        gold_kinds = [str(x) for x in row.get("gold_kinds", [])]
        gold_families = [str(x) for x in row.get("gold_families", [])]
        for kind in gold_kinds or ["unknown"]:
            kind_buckets[kind].append(hit)
            if pred_kind and not hit:
                confusion[(kind, pred_kind)] += 1
        for family in gold_families or ["unknown"]:
            family_buckets[family].append(hit)
            if pred_family and not hit:
                confusion[(family, pred_family)] += 1
        if not hit:
            try:
                margin_misses.append(float(row.get("score_margin", 0.0)))
            except Exception:
                pass

    return {
        "num_rows": len(rows),
        "overall_top1": mean_std([1.0 if bool(r.get("top1_hit", False)) else 0.0 for r in rows]),
        "by_candidate_count": {k: mean_std(v) for k, v in sorted(buckets.items())},
        "by_gold_kind": {k: mean_std(v) for k, v in sorted(kind_buckets.items())},
        "by_gold_family": {k: mean_std(v) for k, v in sorted(family_buckets.items())},
        "miss_score_margin": mean_std(margin_misses),
        "top_confusions": [
            {"gold": gold, "pred": pred, "count": int(count)}
            for (gold, pred), count in confusion.most_common(30)
        ],
    }


def latest_audit_files(root: Path) -> Dict[str, str]:
    audit_dir = root / "research_audits"
    out: Dict[str, str] = {}
    if not audit_dir.exists():
        return out
    for prefix, key in (
        ("provenance_", "latest_provenance"),
        ("cache_audit_", "latest_cache_audit"),
        ("baselines_", "latest_baselines"),
    ):
        cands = sorted(audit_dir.glob(f"{prefix}*.json"), key=lambda p: (p.stat().st_mtime, str(p)))
        if cands:
            out[key] = str(cands[-1])
    return out


def include_tag_in_default_error_analysis(tag: str) -> bool:
    tag = str(tag or "")
    if tag.startswith("sft_ref_"):
        return False
    if tag.endswith("_cache"):
        return False
    return True


def default_prediction_paths(root: Path) -> List[Path]:
    paths: List[Path] = []
    seen: set[str] = set()
    for run in collect_runs(root):
        if not include_tag_in_default_error_analysis(str(run.get("tag", ""))):
            continue
        run_dir = Path(str(run.get("run_dir", "")))
        best_dir = Path(str(run.get("best_dir", ""))) if str(run.get("best_dir", "")) else None
        candidates = []
        if best_dir is not None:
            candidates.append(best_dir / "test_decision_predictions.jsonl")
        candidates.append(run_dir / "test_decision_predictions.jsonl")
        for path in candidates:
            if path.exists():
                key = str(path.resolve())
                if key not in seen:
                    paths.append(path)
                    seen.add(key)
                break
    return paths


def default_prediction_paths_by_tag(root: Path) -> Dict[str, List[Path]]:
    paths_by_tag: Dict[str, List[Path]] = defaultdict(list)
    seen: set[str] = set()
    for run in collect_runs(root):
        tag = str(run.get("tag", ""))
        if not include_tag_in_default_error_analysis(tag):
            continue
        run_dir = Path(str(run.get("run_dir", "")))
        best_dir = Path(str(run.get("best_dir", ""))) if str(run.get("best_dir", "")) else None
        candidates = []
        if best_dir is not None:
            candidates.append(best_dir / "test_decision_predictions.jsonl")
        candidates.append(run_dir / "test_decision_predictions.jsonl")
        for path in candidates:
            if path.exists():
                key = str(path.resolve())
                if key not in seen:
                    paths_by_tag[tag].append(path)
                    seen.add(key)
                break
    return {k: v for k, v in sorted(paths_by_tag.items())}


def markdown_table(report: Dict[str, Any]) -> str:
    lines = ["# Lambda-DRT Research Report", ""]
    lines.append("## Run Summary")
    lines.append("")
    lines.append("| tag | runs | seeds | top1 mean±std | sem-f1 mean±std | traj mean±std | decode mean±std |")
    lines.append("|---|---:|---|---:|---:|---:|---:|")
    for tag, item in sorted((report.get("run_summary") or {}).items()):
        metrics = item.get("metrics", {})
        top1 = metrics.get("test_top1_accuracy", {})
        sem = metrics.get("test_semantic_signature_f1", {})
        traj = metrics.get("test_trajectory_accuracy", {})
        decode = metrics.get("test_decode_complete_rate", {})
        seeds = ",".join(str(x) for x in item.get("seeds", []))
        lines.append(
            f"| {tag} | {item.get('num_runs', 0)} | {seeds} | "
            f"{top1.get('mean', 0.0):.4f}±{top1.get('std', 0.0):.4f} | "
            f"{sem.get('mean', 0.0):.4f}±{sem.get('std', 0.0):.4f} | "
            f"{traj.get('mean', 0.0):.4f}±{traj.get('std', 0.0):.4f} | "
            f"{decode.get('mean', 0.0):.4f}±{decode.get('std', 0.0):.4f} |"
        )

    err = report.get("error_analysis") or {}
    if err.get("num_rows", 0):
        lines.extend(["", "## Error Buckets", ""])
        lines.append("| bucket | top1 mean | n |")
        lines.append("|---|---:|---:|")
        for bucket, stats in sorted((err.get("by_candidate_count") or {}).items()):
            lines.append(f"| {bucket} | {stats.get('mean', 0.0):.4f} | {stats.get('n', 0)} |")
        lines.extend(["", "## Top Confusions", ""])
        lines.append("| gold | pred | count |")
        lines.append("|---|---|---:|")
        for row in (err.get("top_confusions") or [])[:15]:
            lines.append(f"| {row.get('gold', '')} | {row.get('pred', '')} | {row.get('count', 0)} |")
    return "\n".join(lines) + "\n"


def build_report(root: Path, prediction_paths: Optional[Sequence[Path]] = None) -> Dict[str, Any]:
    runs = collect_runs(root)
    if prediction_paths is None:
        paths_by_tag = default_prediction_paths_by_tag(root)
        prediction_paths = [p for paths in paths_by_tag.values() for p in paths]
    else:
        paths_by_tag = {}
    return {
        "root": str(root),
        "num_runs": len(runs),
        "run_summary": summarize_runs(runs),
        "runs": runs,
        "audit_files": latest_audit_files(root),
        "error_analysis": prediction_error_analysis(prediction_paths),
        "error_analysis_by_tag": {
            tag: prediction_error_analysis(paths) for tag, paths in sorted(paths_by_tag.items())
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate lambda-DRT research outputs.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("artifacts/lambda_drt_runtime/cache/lambda_DRT"),
        help="Run namespace root containing sft/, grpo/, and research_audits/.",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        action="append",
        default=None,
        help="Optional test_decision_predictions.jsonl path. Repeatable.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/lambda_drt_runtime/research_report.json"),
    )
    parser.add_argument(
        "--md",
        type=Path,
        default=Path("artifacts/lambda_drt_runtime/research_report.md"),
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    report = build_report(args.root, args.predictions)
    write_json_atomic(args.out, report)
    write_text_atomic(args.md, markdown_table(report))
    print(str(args.out))
    print(str(args.md))


if __name__ == "__main__":
    main()
