#!/usr/bin/env python3
"""Fail-fast checks for paper-run artifact readiness."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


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

REQUIRED_GRPO_ABLATION_TAGS = (
    "grpo_ablate_semantic_reward",
    "grpo_ablate_backtrack_reward",
    "grpo_ablate_sft_anchor",
    "grpo_ablate_candidate_order",
    "grpo_ablate_eval_candidate_cap",
)

SEPARATE_CACHE_GRPO_ABLATION_TAGS = (
    "grpo_ablate_candidate_order",
    "grpo_ablate_eval_candidate_cap",
)


def expected_sft_ref_tag(tag: str, seed: int) -> str:
    return f"sft_ref_{tag}_seed{int(seed)}"


def is_allowed_report_tag(tag: str, run_summary: Dict[str, Any]) -> bool:
    tag = str(tag or "")
    if tag in {"sft", "grpo_main", *REQUIRED_GRPO_ABLATION_TAGS}:
        return True
    for ablation_tag in SEPARATE_CACHE_GRPO_ABLATION_TAGS:
        item = run_summary.get(ablation_tag, {}) if isinstance(run_summary, dict) else {}
        seeds = [int(x) for x in (item.get("seeds", []) if isinstance(item, dict) else [])]
        if tag in {expected_sft_ref_tag(ablation_tag, seed) for seed in seeds}:
            return True
    return False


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


def latest(path: Path, pattern: str) -> Optional[Path]:
    cands = sorted(path.glob(pattern), key=lambda p: (p.stat().st_mtime, str(p)))
    return cands[-1] if cands else None


def latest_matching_key(path: Path, pattern: str, desired_keys: List[str], key_path: List[str]) -> Optional[Path]:
    cands = sorted(path.glob(pattern), key=lambda p: (p.stat().st_mtime, str(p)))
    if not cands:
        return None
    desired = {str(k) for k in desired_keys if str(k)}
    if not desired:
        return cands[-1]
    matches: List[Path] = []
    for cand in cands:
        payload = read_json(cand)
        cur: Any = payload
        for part in key_path:
            cur = (cur.get(part, {}) if isinstance(cur, dict) else {})
        if str(cur or "") in desired:
            matches.append(cand)
    return matches[-1] if matches else cands[-1]


def splits_present_with_rows(payload: Dict[str, Any]) -> Dict[str, Any]:
    split_reports = payload.get("splits", {}) if isinstance(payload, dict) else {}
    detail: Dict[str, Any] = {}
    ok = True
    for split in ("train", "dev", "test"):
        item = split_reports.get(split, {}) if isinstance(split_reports, dict) else {}
        missing = bool((item or {}).get("missing", True))
        rows = int((item or {}).get("rows", 0) or 0)
        split_ok = (not missing) and rows > 0
        detail[split] = {"missing": missing, "rows": rows, "ok": split_ok}
        ok = ok and split_ok
    return {"ok": ok, "detail": detail}


def check_gate(root: Path, report_path: Path) -> Dict[str, Any]:
    audit_dir = root / "research_audits"
    report = read_json(report_path)
    run_summary = report.get("run_summary", {}) if report else {}
    sft = run_summary.get("sft", {}) if isinstance(run_summary, dict) else {}
    grpo = run_summary.get("grpo_main", {}) if isinstance(run_summary, dict) else {}
    main_report_keys = sorted(
        {
            str(k)
            for item in (sft, grpo)
            for k in (item.get("shared_cache_keys", []) if isinstance(item, dict) else [])
            if str(k)
        }
    )
    provenance_path = latest_matching_key(audit_dir, "provenance_*.json", main_report_keys, ["expected_shared_cache_key"])
    audit_path = latest_matching_key(audit_dir, "cache_audit_*.json", main_report_keys, ["shared_cache", "key"])
    baseline_path = latest_matching_key(audit_dir, "baselines_*.json", main_report_keys, ["shared_cache_key"])

    checks: List[Dict[str, Any]] = []

    def add(name: str, ok: bool, detail: Any = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("provenance_exists", provenance_path is not None, str(provenance_path or ""))
    provenance_key = ""
    if provenance_path is not None:
        prov = read_json(provenance_path)
        provenance_key = str(prov.get("expected_shared_cache_key", ""))
        flags = prov.get("paper_readiness_flags", {}) or {}
        add("no_sid_overlap", not bool(flags.get("has_sid_overlap", True)), flags)
        add("no_normalized_text_overlap", not bool(flags.get("has_normalized_text_overlap", True)), flags)
        add("no_within_split_sid_duplicates", not bool(flags.get("has_within_split_sid_duplicates", True)), flags)
        add("no_within_split_text_duplicates", not bool(flags.get("has_within_split_text_duplicates", True)), flags)
        add("no_missing_sid", not bool(flags.get("has_missing_sid", True)), flags)
        add("no_missing_normalized_text", not bool(flags.get("has_missing_normalized_text", True)), flags)
        add("uses_gold_graph_candidates_declared", bool(flags.get("uses_gold_graph_candidates", False)), flags)

    add("cache_audit_exists", audit_path is not None, str(audit_path or ""))
    audit_key = ""
    if audit_path is not None:
        audit = read_json(audit_path)
        audit_key = str(((audit.get("shared_cache", {}) or {}).get("key", "")))
        flags = audit.get("paper_readiness_flags", {}) or {}
        audit_splits = splits_present_with_rows(audit)
        add("cache_audit_all_splits_present", bool(audit_splits["ok"]), audit_splits["detail"])
        add("cache_has_bind_lambda_coverage", bool(flags.get("has_bind_lambda_coverage", False)), flags)
        add("cache_has_no_zero_gold_rows", not bool(flags.get("has_no_gold_rows", True)), flags)
        add("cache_has_no_split_overlap", not bool(flags.get("has_split_overlap", True)), flags)

    add("cache_baselines_exist", baseline_path is not None, str(baseline_path or ""))
    baseline_key = ""
    if baseline_path is not None:
        baseline = read_json(baseline_path)
        baseline_key = str(baseline.get("shared_cache_key", ""))
        baseline_splits = splits_present_with_rows(baseline)
        add("cache_baselines_all_splits_present", bool(baseline_splits["ok"]), baseline_splits["detail"])

    add("research_report_exists", report_path.exists(), str(report_path))
    unexpected_tags = [
        str(tag)
        for tag in sorted(run_summary)
        if not is_allowed_report_tag(str(tag), run_summary)
    ] if isinstance(run_summary, dict) else []
    add("no_unexpected_report_tags", not bool(unexpected_tags), unexpected_tags)
    declared_main_keys = sorted({k for k in (provenance_key, audit_key, baseline_key) if k})
    add(
        "main_cache_keys_consistent",
        bool(main_report_keys)
        and len(main_report_keys) == 1
        and (not declared_main_keys or set(declared_main_keys) == set(main_report_keys)),
        {
            "report_main_keys": main_report_keys,
            "provenance_key": provenance_key,
            "audit_key": audit_key,
            "baseline_key": baseline_key,
        },
    )
    add("sft_has_three_seeds", len(sft.get("seeds", [])) >= 3, sft.get("seeds", []))
    add("grpo_has_three_seeds", len(grpo.get("seeds", [])) >= 3, grpo.get("seeds", []))
    for tag, item in (("sft", sft), ("grpo_main", grpo)):
        metrics = item.get("metrics", {}) if isinstance(item, dict) else {}
        for metric in PRIMARY_METRICS:
            stat = metrics.get(metric, {}) if isinstance(metrics, dict) else {}
            add(
                f"{tag}_{metric}_has_three_values",
                int((stat or {}).get("n", 0)) >= 3,
                stat,
            )
        gold_replay = metrics.get("test_gold_replay_success_rate", {}) if isinstance(metrics, dict) else {}
        add(
            f"{tag}_gold_replay_success_is_complete",
            float((gold_replay or {}).get("min", 0.0)) >= 1.0,
            gold_replay,
        )
        decode_complete = metrics.get("test_decode_complete_rate", {}) if isinstance(metrics, dict) else {}
        add(
            f"{tag}_decode_success_is_complete",
            float((decode_complete or {}).get("min", 0.0)) >= 1.0,
            decode_complete,
        )
    for tag in REQUIRED_GRPO_ABLATION_TAGS:
        item = run_summary.get(tag, {}) if isinstance(run_summary, dict) else {}
        exists = isinstance(item, dict) and int(item.get("num_runs", 0)) >= 1
        add(f"{tag}_exists", exists, item.get("seeds", []) if isinstance(item, dict) else [])
        metrics = item.get("metrics", {}) if isinstance(item, dict) else {}
        for metric in PRIMARY_METRICS:
            stat = metrics.get(metric, {}) if isinstance(metrics, dict) else {}
            add(
                f"{tag}_{metric}_has_value",
                int((stat or {}).get("n", 0)) >= 1,
                stat,
            )
        gold_replay = metrics.get("test_gold_replay_success_rate", {}) if isinstance(metrics, dict) else {}
        add(
            f"{tag}_gold_replay_success_is_complete",
            float((gold_replay or {}).get("min", 0.0)) >= 1.0,
            gold_replay,
        )
        decode_complete = metrics.get("test_decode_complete_rate", {}) if isinstance(metrics, dict) else {}
        add(
            f"{tag}_decode_success_is_complete",
            float((decode_complete or {}).get("min", 0.0)) >= 1.0,
            decode_complete,
        )
    for tag in (
        "grpo_ablate_semantic_reward",
        "grpo_ablate_backtrack_reward",
        "grpo_ablate_sft_anchor",
    ):
        item = run_summary.get(tag, {}) if isinstance(run_summary, dict) else {}
        ablation_keys = sorted(str(x) for x in (item.get("shared_cache_keys", []) if isinstance(item, dict) else []) if str(x))
        add(
            f"{tag}_uses_main_cache",
            bool(main_report_keys) and ablation_keys == main_report_keys,
            {"main_cache_keys": main_report_keys, "ablation_keys": ablation_keys},
        )
    for tag in SEPARATE_CACHE_GRPO_ABLATION_TAGS:
        item = run_summary.get(tag, {}) if isinstance(run_summary, dict) else {}
        seeds = [int(x) for x in (item.get("seeds", []) if isinstance(item, dict) else [])]
        ablation_keys = sorted(str(x) for x in (item.get("shared_cache_keys", []) if isinstance(item, dict) else []) if str(x))
        add(
            f"{tag}_uses_distinct_ablation_cache",
            bool(main_report_keys)
            and bool(ablation_keys)
            and len(ablation_keys) == 1
            and set(ablation_keys).isdisjoint(set(main_report_keys)),
            {"main_cache_keys": main_report_keys, "ablation_keys": ablation_keys},
        )
        ref_details: List[Dict[str, Any]] = []
        ref_ok = bool(seeds)
        for seed in seeds:
            ref_tag = expected_sft_ref_tag(tag, seed)
            ref_item = run_summary.get(ref_tag, {}) if isinstance(run_summary, dict) else {}
            ref_keys = sorted(
                str(x)
                for x in (ref_item.get("shared_cache_keys", []) if isinstance(ref_item, dict) else [])
                if str(x)
            )
            ref_seeds = [int(x) for x in (ref_item.get("seeds", []) if isinstance(ref_item, dict) else [])]
            ref_has_run = int(ref_item.get("num_runs", 0) if isinstance(ref_item, dict) else 0) >= 1
            keys_match = bool(ablation_keys) and ref_keys == ablation_keys
            seed_match = seed in ref_seeds
            ref_details.append(
                {
                    "seed": seed,
                    "expected_ref_tag": ref_tag,
                    "ref_has_run": ref_has_run,
                    "ref_seeds": ref_seeds,
                    "seed_match": seed_match,
                    "ablation_keys": ablation_keys,
                    "ref_keys": ref_keys,
                    "keys_match": keys_match,
                }
            )
            ref_ok = ref_ok and ref_has_run and seed_match and keys_match
        add(f"{tag}_has_matching_sft_reference", ref_ok, ref_details)
    for tag, item in sorted(run_summary.items()):
        protocol_mismatches = item.get("protocol_mismatch_runs", []) if isinstance(item, dict) else []
        add(f"{tag}_protocol_consistent_across_seeds", not bool(protocol_mismatches), protocol_mismatches)
        mismatches = item.get("config_mismatch_runs", []) if isinstance(item, dict) else []
        add(f"{tag}_config_matches_tag", not bool(mismatches), mismatches)

    ok = all(bool(c["ok"]) for c in checks)
    return {
        "ok": ok,
        "root": str(root),
        "report_path": str(report_path),
        "provenance_path": str(provenance_path or ""),
        "cache_audit_path": str(audit_path or ""),
        "baseline_path": str(baseline_path or ""),
        "checks": checks,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check paper artifact readiness.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("artifacts/lambda_drt_runtime/cache/lambda_DRT"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("artifacts/lambda_drt_runtime/research_report.json"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/lambda_drt_runtime/research_readiness_gate.json"),
    )
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any check fails.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    result = check_gate(args.root, args.report)
    write_json_atomic(args.out, result)
    failed = [c for c in result["checks"] if not c["ok"]]
    print(json.dumps({"ok": result["ok"], "failed": failed}, ensure_ascii=False, indent=2, sort_keys=True))
    if args.strict and failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
