#!/usr/bin/env python3
from __future__ import annotations
"""Build a dedicated dataset of decision_points guard-hit examples and auto-analyze them."""

import argparse
import json
import math
import re
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.lambda_DRT import (  # noqa: E402
    DATASET_PMB,
    MAX_DECISION_STEPS_PER_EX,
    STAGE_TAG_FULL_DRT,
    FullDRTExample,
    PromptEncoder,
    RolloutEngine,
    build_provider_for_dataset,
    resolve_data_paths,
)


SID_RE = re.compile(r"^p\d{2}/d\d{4}$")


@dataclass
class ReplayResult:
    guard_hit: bool
    stop_reason: str
    executed_steps: int
    state_step: int
    unresolved_units: int
    unresolved_nodes: int
    unresolved_edges: int
    unresolved_lambda_slots: int
    decision_focus: str
    constructed_events: int
    constructed_refs: int


def _looks_like_jsonl_file(path: Path) -> bool:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip().lstrip("\ufeff")
            if not line:
                continue
            return line.startswith("{")
    return False


def _iter_pmb_jsonl(path: Path) -> Iterator[FullDRTExample]:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip().lstrip("\ufeff")
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            sid = str(obj.get("sid") or obj.get("sentence_id") or obj.get("id") or "").strip()
            sbn_text = str(obj.get("sbn_text") or obj.get("sbn") or "").strip()
            raw_text = str(obj.get("raw_text") or obj.get("raw") or "").strip()
            if not sid or not sbn_text:
                continue
            meta = {
                "dataset": obj.get("dataset", DATASET_PMB),
                "language": obj.get("language", ""),
                "split": obj.get("split", ""),
                "split_variant": obj.get("split_variant", ""),
                "source_file": obj.get("source_file", ""),
                "stage": obj.get("stage", STAGE_TAG_FULL_DRT),
                "decision_type": "semantic_full_drt",
            }
            yield FullDRTExample(sid=sid, raw_text=raw_text, sbn_text=sbn_text, metadata=meta)


def _iter_pmb_triplet(path: Path) -> Iterator[FullDRTExample]:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        lines = [x.rstrip("\n") for x in f]
    i = 0
    n = len(lines)
    while i < n:
        while i < n and not lines[i].strip():
            i += 1
        if i >= n:
            break
        sid = lines[i].strip()
        if not SID_RE.match(sid):
            i += 1
            continue
        if i + 2 >= n:
            break
        raw_text = lines[i + 1].strip()
        sbn_text = lines[i + 2].strip()
        i += 3
        if not sbn_text:
            continue
        yield FullDRTExample(
            sid=sid,
            raw_text=raw_text,
            sbn_text=sbn_text,
            metadata={
                "dataset": DATASET_PMB,
                "decision_type": "semantic_full_drt",
                "stage": STAGE_TAG_FULL_DRT,
            },
        )


def iter_examples_for_split(provider: Any, dataset: str, split_path: Path, split_name: str) -> Iterator[Any]:
    dataset_key = str(dataset or "").strip().lower()
    if dataset_key == DATASET_PMB:
        if _looks_like_jsonl_file(split_path):
            yield from _iter_pmb_jsonl(split_path)
        else:
            yield from _iter_pmb_triplet(split_path)
        return

    data = split_path.read_bytes()
    if split_name == "train":
        exs, _, _ = provider.parse_examples(data, b"", b"")
    elif split_name == "dev":
        _, exs, _ = provider.parse_examples(b"", data, b"")
    else:
        _, _, exs = provider.parse_examples(b"", b"", data)
    for ex in exs:
        yield ex


def _safe_json_dump_line(fp: Any, obj: Dict[str, Any]) -> None:
    fp.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _as_int(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except Exception:
        return int(default)


def _quantile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    if q <= 0:
        return float(min(values))
    if q >= 1:
        return float(max(values))
    xs = sorted(values)
    pos = q * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(xs[lo])
    w = pos - lo
    return float(xs[lo] * (1.0 - w) + xs[hi] * w)


def _unresolved_counts(provider: Any, state: Any) -> Tuple[int, int, int]:
    unresolved_nodes = 0
    unresolved_edges = 0
    unresolved_lambda_slots = 0
    try:
        if hasattr(provider, "_unresolved_nodes"):
            unresolved_nodes = len(provider._unresolved_nodes(state))  # type: ignore[attr-defined]
    except Exception:
        unresolved_nodes = 0
    try:
        if hasattr(provider, "_unresolved_edges"):
            unresolved_edges = len(provider._unresolved_edges(state))  # type: ignore[attr-defined]
    except Exception:
        unresolved_edges = 0
    try:
        if hasattr(provider, "_unresolved_lambda_slots"):
            unresolved_lambda_slots = len(provider._unresolved_lambda_slots(state))  # type: ignore[attr-defined]
    except Exception:
        unresolved_lambda_slots = 0
    return unresolved_nodes, unresolved_edges, unresolved_lambda_slots


def replay_with_guard(provider: Any, engine: RolloutEngine, ex: Any, initial_state: Any, max_steps: int) -> ReplayResult:
    state = initial_state.clone()
    oracle_step = 0
    step_guard = 0
    stop_reason = "done"

    while not state.done:
        step_guard += 1
        if step_guard > max_steps:
            stop_reason = "guard_max_steps"
            break
        legal = engine.legal_transitions(state)
        if len(legal) == 0:
            stop_reason = "dead_end_no_legal_actions"
            break
        legal_actions = [a for a, _ in legal]
        gold_ids = provider.gold_action_ids(ex, state, legal_actions, oracle_step=oracle_step)
        if len(legal_actions) == 1:
            state = legal[0][1]
            oracle_step += 1
            continue
        chosen_next = None
        gold_set = set(gold_ids)
        for action, ns in legal:
            if action.aid in gold_set:
                chosen_next = ns
                break
        if chosen_next is None:
            stop_reason = "oracle_gold_missing_in_legal"
            break
        state = chosen_next
        oracle_step += 1

    unresolved_nodes, unresolved_edges, unresolved_lambda_slots = _unresolved_counts(provider, state)
    return ReplayResult(
        guard_hit=(stop_reason == "guard_max_steps"),
        stop_reason=stop_reason,
        executed_steps=_as_int(step_guard if stop_reason == "guard_max_steps" else max(0, step_guard)),
        state_step=_as_int(getattr(state, "step", 0)),
        unresolved_units=_as_int(len(state.unresolved_units()) if hasattr(state, "unresolved_units") else 0),
        unresolved_nodes=_as_int(unresolved_nodes),
        unresolved_edges=_as_int(unresolved_edges),
        unresolved_lambda_slots=_as_int(unresolved_lambda_slots),
        decision_focus=str((getattr(state, "data", {}) or {}).get("decision_focus", "")),
        constructed_events=_as_int(len(getattr(state, "constructed_events", []) or [])),
        constructed_refs=_as_int(len(getattr(state, "constructed_refs", []) or [])),
    )


def _static_graph_features(provider: Any, ex: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "raw_word_count": len(str(getattr(ex, "raw_text", "") or "").split()),
        "sbn_token_count": len(str(getattr(ex, "sbn_text", "") or "").split()),
        "node_count": 0,
        "edge_count": 0,
        "edge_to_node_ratio": 0.0,
        "relation_family_counts": {},
        "relation_family_dominant": "",
        "oracle_trace_len_formula": 0,
    }
    if not (hasattr(provider, "_parse_sbn_graph") and hasattr(ex, "sbn_text")):
        return out
    try:
        concepts, edges = provider._parse_sbn_graph(str(getattr(ex, "sbn_text", "")))  # type: ignore[attr-defined]
    except Exception:
        return out

    node_count = int(len(concepts))
    edge_count = int(len(edges))
    fam = Counter(str(e.get("family", "semantic_relation")) for e in edges)
    dominant = ""
    if fam:
        dominant = max(fam.items(), key=lambda kv: kv[1])[0]
    out.update(
        {
            "node_count": node_count,
            "edge_count": edge_count,
            "edge_to_node_ratio": float(edge_count / max(1, node_count)),
            "relation_family_counts": dict(fam),
            "relation_family_dominant": dominant,
            "oracle_trace_len_formula": int(node_count + (2 * edge_count) + 1),
        }
    )
    return out


def _oracle_trace_len(provider: Any, ex: Any, initial_state: Any) -> int:
    try:
        trace = provider.build_oracle_trace(ex, initial_state)
        return int(len(trace))
    except Exception:
        return 0


def _split_map(train: Path, dev: Path, test: Path, wanted: List[str]) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    mapping = {"train": train, "dev": dev, "test": test}
    for s in wanted:
        k = s.strip().lower()
        if k in mapping:
            out[k] = mapping[k]
    return out


def _write_analysis_md(path: Path, summary: Dict[str, Any]) -> None:
    lines: List[str] = []
    lines.append("# Guard-Hit Dataset Analysis")
    lines.append("")
    lines.append(f"- Dataset: `{summary.get('dataset')}`")
    lines.append(f"- Max decision steps: `{summary.get('max_decision_steps')}`")
    lines.append(
        f"- Scanned examples: `{summary.get('totals', {}).get('scanned', 0)}`, "
        f"guard hits: `{summary.get('totals', {}).get('guard_hits', 0)}`, "
        f"hit rate: `{summary.get('totals', {}).get('guard_hit_rate', 0.0):.4%}`"
    )
    lines.append("")

    by_split = summary.get("by_split", {})
    if by_split:
        lines.append("## Split Breakdown")
        lines.append("")
        for split, stats in by_split.items():
            lines.append(
                f"- `{split}`: scanned `{stats.get('scanned', 0)}`, "
                f"guard hits `{stats.get('guard_hits', 0)}`, "
                f"hit rate `{stats.get('guard_hit_rate', 0.0):.4%}`"
            )
        lines.append("")

    trace_stats = summary.get("hit_trace_len_stats", {})
    if trace_stats:
        lines.append("## Trace Length Signature")
        lines.append("")
        lines.append(
            "- Guard-hit examples have long oracle trajectories "
            f"(mean `{trace_stats.get('mean', 0.0):.2f}`, "
            f"p50 `{trace_stats.get('p50', 0.0):.2f}`, "
            f"p90 `{trace_stats.get('p90', 0.0):.2f}`, "
            f"max `{trace_stats.get('max', 0.0):.2f}`)."
        )
        lines.append("")

    complexity = summary.get("hit_complexity_stats", {})
    if complexity:
        lines.append("## Structural Complexity")
        lines.append("")
        lines.append(
            "- Typical guard-hit sample complexity: "
            f"nodes mean `{complexity.get('node_count_mean', 0.0):.2f}`, "
            f"edges mean `{complexity.get('edge_count_mean', 0.0):.2f}`, "
            f"edge/node mean `{complexity.get('edge_to_node_ratio_mean', 0.0):.3f}`."
        )
        lines.append("")

    top_fam = summary.get("top_relation_families_in_hits", [])
    if top_fam:
        lines.append("## Top Relation Families In Guard Hits")
        lines.append("")
        for item in top_fam:
            lines.append(
                f"- `{item.get('family')}`: count `{item.get('count')}`, "
                f"share `{item.get('share', 0.0):.2%}`"
            )
        lines.append("")

    enriched = summary.get("relation_family_enrichment", [])
    if enriched:
        lines.append("## Relation Family Enrichment (Hit vs Overall)")
        lines.append("")
        for item in enriched:
            lines.append(
                f"- `{item.get('family')}`: lift `{item.get('lift', 0.0):.3f}` "
                f"(hit `{item.get('hit_share', 0.0):.2%}` vs overall `{item.get('all_share', 0.0):.2%}`)"
            )
        lines.append("")

    validation = summary.get("prediction_validation", {})
    if validation:
        lines.append("## Prediction Validation")
        lines.append("")
        lines.append(
            f"- validated `{validation.get('checked_examples', 0)}` examples, "
            f"mismatches `{validation.get('mismatches', 0)}`, "
            f"agreement `{validation.get('agreement', 0.0):.2%}`."
        )
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> Dict[str, Any]:
    dataset = str(args.dataset).strip().lower()
    splits = [x.strip().lower() for x in str(args.splits).split(",") if x.strip()]
    max_steps = int(args.max_decision_steps)
    max_examples = int(args.max_examples)
    progress_every = max(1, int(args.progress_every))
    validate_sample = max(0, int(args.validate_sample))

    provider = build_provider_for_dataset(dataset)
    engine = RolloutEngine(provider, PromptEncoder())

    train_p, dev_p, test_p = resolve_data_paths(dataset)
    split_paths = _split_map(train_p, dev_p, test_p, splits)
    if not split_paths:
        raise ValueError(f"No valid split selected from: {splits}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.output_dir).resolve()
    run_dir = out_root / f"{dataset}_guard_hits_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    hit_files: Dict[str, Any] = {}
    id_files: Dict[str, Any] = {}
    for split in split_paths:
        hit_files[split] = (run_dir / f"{split}.guard_hit.jsonl").open("w", encoding="utf-8")
        id_files[split] = (run_dir / f"{split}.guard_hit.ids.txt").open("w", encoding="utf-8")
    combined_fp = (run_dir / "all.guard_hit.jsonl").open("w", encoding="utf-8")

    scanned_by_split: Dict[str, int] = defaultdict(int)
    hits_by_split: Dict[str, int] = defaultdict(int)
    stop_reason_counter: Counter[str] = Counter()

    all_family_counter: Counter[str] = Counter()
    hit_family_counter: Counter[str] = Counter()
    hit_dominant_family_counter: Counter[str] = Counter()
    hit_stage_counter: Counter[str] = Counter()
    hit_split_variant_counter: Counter[str] = Counter()
    hit_decision_focus_counter: Counter[str] = Counter()

    hit_trace_lens: List[float] = []
    hit_node_counts: List[float] = []
    hit_edge_counts: List[float] = []
    hit_ratio: List[float] = []

    checked_examples = 0
    mismatches = 0
    val_tp = 0
    val_tn = 0
    val_fp = 0
    val_fn = 0

    t0 = time.time()
    for split, path in split_paths.items():
        print(f"[scan] split={split} path={path}", flush=True)
        for idx, ex in enumerate(iter_examples_for_split(provider, dataset, path, split), start=1):
            if max_examples > 0 and idx > max_examples:
                break
            scanned_by_split[split] += 1

            static = _static_graph_features(provider, ex)
            node_count = int(static.get("node_count", 0))
            edge_count = int(static.get("edge_count", 0))
            for fam, cnt in (static.get("relation_family_counts", {}) or {}).items():
                all_family_counter[str(fam)] += int(cnt)

            # Fast predictor for FullDRT examples.
            predicted_guard_hit = bool(static.get("oracle_trace_len_formula", 0) > max_steps)
            oracle_trace_len = int(static.get("oracle_trace_len_formula", 0))
            replay: Optional[ReplayResult] = None

            needs_exact = False
            if predicted_guard_hit and args.verify_predicted_hits:
                needs_exact = True
            if (not predicted_guard_hit) and checked_examples < validate_sample:
                needs_exact = True

            if needs_exact:
                try:
                    init_state = provider.init_state(ex)
                    if oracle_trace_len <= 0:
                        oracle_trace_len = _oracle_trace_len(provider, ex, init_state)
                    replay = replay_with_guard(provider, engine, ex, init_state, max_steps)
                    checked_examples += 1
                    if predicted_guard_hit == replay.guard_hit:
                        if replay.guard_hit:
                            val_tp += 1
                        else:
                            val_tn += 1
                    else:
                        mismatches += 1
                        if predicted_guard_hit:
                            val_fp += 1
                        else:
                            val_fn += 1
                except Exception:
                    replay = None

            guard_hit = predicted_guard_hit
            stop_reason = "predicted_oracle_overflow" if guard_hit else "not_guard_hit"
            decision_focus = ""
            state_step = max_steps if guard_hit else 0
            unresolved_units = 0
            unresolved_nodes = 0
            unresolved_edges = 0
            unresolved_lambda_slots = 0
            constructed_events = 0
            constructed_refs = 0

            if replay is not None:
                guard_hit = bool(replay.guard_hit)
                stop_reason = str(replay.stop_reason)
                decision_focus = str(replay.decision_focus)
                state_step = int(replay.state_step)
                unresolved_units = int(replay.unresolved_units)
                unresolved_nodes = int(replay.unresolved_nodes)
                unresolved_edges = int(replay.unresolved_edges)
                unresolved_lambda_slots = int(replay.unresolved_lambda_slots)
                constructed_events = int(replay.constructed_events)
                constructed_refs = int(replay.constructed_refs)
            elif guard_hit:
                stop_reason = "predicted_oracle_overflow"
                state_step = max_steps

            stop_reason_counter[stop_reason] += 1

            if guard_hit:
                hits_by_split[split] += 1
                fam_counts = dict(static.get("relation_family_counts", {}) or {})
                for fam, cnt in fam_counts.items():
                    hit_family_counter[str(fam)] += int(cnt)
                dom = str(static.get("relation_family_dominant", "") or "")
                if dom:
                    hit_dominant_family_counter[dom] += 1

                meta = dict(getattr(ex, "metadata", {}) or {})
                stage = str(meta.get("stage", "") or "")
                split_variant = str(meta.get("split_variant", "") or "")
                hit_stage_counter[stage] += 1
                if split_variant:
                    hit_split_variant_counter[split_variant] += 1
                if decision_focus:
                    hit_decision_focus_counter[decision_focus] += 1

                hit_trace_lens.append(float(oracle_trace_len))
                hit_node_counts.append(float(node_count))
                hit_edge_counts.append(float(edge_count))
                hit_ratio.append(float(static.get("edge_to_node_ratio", 0.0)))

                record = {
                    "sid": str(getattr(ex, "sid", "")),
                    "split": split,
                    "index_in_split": idx,
                    "max_decision_steps": max_steps,
                    "guard_hit": True,
                    "guard_detect_mode": "exact" if replay is not None else "predicted_formula",
                    "stop_reason": stop_reason,
                    "state_step_at_stop": state_step,
                    "oracle_trace_len": int(oracle_trace_len),
                    "overflow_margin": int(max(0, oracle_trace_len - max_steps)),
                    "raw_text": str(getattr(ex, "raw_text", "")),
                    "sbn_text": str(getattr(ex, "sbn_text", "")),
                    "metadata": dict(getattr(ex, "metadata", {}) or {}),
                    "features": {
                        **static,
                        "unresolved_units_at_stop": int(unresolved_units),
                        "unresolved_nodes_at_stop": int(unresolved_nodes),
                        "unresolved_edges_at_stop": int(unresolved_edges),
                        "unresolved_lambda_slots_at_stop": int(unresolved_lambda_slots),
                        "constructed_events_at_stop": int(constructed_events),
                        "constructed_refs_at_stop": int(constructed_refs),
                        "decision_focus_at_stop": decision_focus,
                    },
                }
                _safe_json_dump_line(hit_files[split], record)
                _safe_json_dump_line(combined_fp, record)
                id_files[split].write(f"{record['sid']}\n")

            if idx == 1 or idx % progress_every == 0:
                elapsed = max(1e-6, time.time() - t0)
                scanned = sum(scanned_by_split.values())
                hits = sum(hits_by_split.values())
                print(
                    f"[scan] split={split} idx={idx} scanned={scanned} "
                    f"guard_hits={hits} hit_rate={hits/max(1, scanned):.4%} "
                    f"ex/s={scanned/elapsed:.2f}",
                    flush=True,
                )

    for fp in hit_files.values():
        fp.flush()
        fp.close()
    for fp in id_files.values():
        fp.flush()
        fp.close()
    combined_fp.flush()
    combined_fp.close()

    total_scanned = int(sum(scanned_by_split.values()))
    total_hits = int(sum(hits_by_split.values()))
    family_total_all = max(1, sum(all_family_counter.values()))
    family_total_hits = max(1, sum(hit_family_counter.values()))

    top_hit_fams = []
    for fam, cnt in hit_family_counter.most_common(12):
        top_hit_fams.append(
            {
                "family": fam,
                "count": int(cnt),
                "share": float(cnt / family_total_hits),
            }
        )

    enrichment_rows = []
    for fam in sorted(set(all_family_counter) | set(hit_family_counter)):
        hc = int(hit_family_counter.get(fam, 0))
        ac = int(all_family_counter.get(fam, 0))
        hshare = float(hc / family_total_hits) if family_total_hits > 0 else 0.0
        ashare = float(ac / family_total_all) if family_total_all > 0 else 0.0
        lift = float(hshare / ashare) if ashare > 0 else 0.0
        enrichment_rows.append(
            {
                "family": fam,
                "hit_count": hc,
                "all_count": ac,
                "hit_share": hshare,
                "all_share": ashare,
                "lift": lift,
            }
        )
    enrichment_rows.sort(key=lambda x: x["lift"], reverse=True)

    by_split = {}
    for split in split_paths:
        s_scanned = int(scanned_by_split.get(split, 0))
        s_hits = int(hits_by_split.get(split, 0))
        by_split[split] = {
            "scanned": s_scanned,
            "guard_hits": s_hits,
            "guard_hit_rate": float(s_hits / max(1, s_scanned)),
        }

    validation = {}
    if checked_examples > 0:
        validation = {
            "checked_examples": int(checked_examples),
            "mismatches": int(mismatches),
            "agreement": float((checked_examples - mismatches) / max(1, checked_examples)),
            "tp": int(val_tp),
            "tn": int(val_tn),
            "fp": int(val_fp),
            "fn": int(val_fn),
        }

    summary = {
        "created_at": datetime.now().isoformat(),
        "dataset": dataset,
        "splits": list(split_paths.keys()),
        "max_decision_steps": int(max_steps),
        "max_examples_per_split": int(max_examples),
        "verify_predicted_hits": bool(args.verify_predicted_hits),
        "validate_sample": int(validate_sample),
        "paths": {
            "run_dir": str(run_dir),
            "combined_guard_hits": str(run_dir / "all.guard_hit.jsonl"),
            "per_split_guard_hits": {
                split: str(run_dir / f"{split}.guard_hit.jsonl") for split in split_paths
            },
            "per_split_ids": {
                split: str(run_dir / f"{split}.guard_hit.ids.txt") for split in split_paths
            },
        },
        "totals": {
            "scanned": total_scanned,
            "guard_hits": total_hits,
            "guard_hit_rate": float(total_hits / max(1, total_scanned)),
        },
        "by_split": by_split,
        "stop_reason_counts": dict(stop_reason_counter),
        "hit_trace_len_stats": {
            "count": len(hit_trace_lens),
            "mean": float(sum(hit_trace_lens) / max(1, len(hit_trace_lens))),
            "p50": _quantile(hit_trace_lens, 0.5),
            "p90": _quantile(hit_trace_lens, 0.9),
            "p99": _quantile(hit_trace_lens, 0.99),
            "max": float(max(hit_trace_lens) if hit_trace_lens else 0.0),
        },
        "hit_complexity_stats": {
            "node_count_mean": float(sum(hit_node_counts) / max(1, len(hit_node_counts))),
            "edge_count_mean": float(sum(hit_edge_counts) / max(1, len(hit_edge_counts))),
            "edge_to_node_ratio_mean": float(sum(hit_ratio) / max(1, len(hit_ratio))),
        },
        "top_relation_families_in_hits": top_hit_fams,
        "relation_family_enrichment": enrichment_rows[:12],
        "hit_dominant_family_counts": dict(hit_dominant_family_counter),
        "hit_stage_counts": dict(hit_stage_counter),
        "hit_split_variant_counts": dict(hit_split_variant_counter),
        "hit_decision_focus_counts": dict(hit_decision_focus_counter),
        "prediction_validation": validation,
    }

    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    analysis_md_path = run_dir / "analysis.md"
    _write_analysis_md(analysis_md_path, summary)

    manifest = {
        "summary_json": str(summary_path),
        "analysis_md": str(analysis_md_path),
        "created_at": datetime.now().isoformat(),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    archive_base = str(run_dir)
    archive_path = shutil.make_archive(archive_base, "gztar", root_dir=str(run_dir))
    summary["paths"]["archive"] = archive_path
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Screen decision_points guard-hit samples and package them into a dedicated dataset "
            "with automatic structural analysis."
        )
    )
    parser.add_argument("--dataset", type=str, default=DATASET_PMB, help="Dataset key: pmb / ppattach")
    parser.add_argument(
        "--splits",
        type=str,
        default="train,dev,test",
        help="Comma-separated splits to scan. Example: train or train,dev,test",
    )
    parser.add_argument(
        "--max-decision-steps",
        type=int,
        default=MAX_DECISION_STEPS_PER_EX,
        help="Guard threshold (same semantic as MAX_DECISION_STEPS_PER_EX).",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=0,
        help="Per-split scan cap. 0 means full split.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
        help="Progress logging cadence by examples.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "artifacts" / "guard_hit_dataset"),
        help="Output root directory.",
    )
    parser.add_argument(
        "--verify-predicted-hits",
        action="store_true",
        default=False,
        help="Replay predicted overflow examples to confirm exact guard-hit behavior.",
    )
    parser.add_argument(
        "--no-verify-predicted-hits",
        action="store_false",
        dest="verify_predicted_hits",
        help="Skip replay for predicted overflow examples (fast mode).",
    )
    parser.add_argument(
        "--validate-sample",
        type=int,
        default=400,
        help=(
            "Exact replay on up to N predicted-non-hit examples for validation. "
            "Set 0 to disable."
        ),
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    summary = run(args)
    print("[done] guard-hit dataset packaged.", flush=True)
    print(f"[done] run_dir={summary['paths']['run_dir']}", flush=True)
    print(f"[done] summary={summary['paths']['run_dir']}/summary.json", flush=True)
    print(f"[done] archive={summary['paths'].get('archive','')}", flush=True)
    print(
        f"[done] scanned={summary['totals']['scanned']} "
        f"guard_hits={summary['totals']['guard_hits']} "
        f"rate={summary['totals']['guard_hit_rate']:.4%}",
        flush=True,
    )


if __name__ == "__main__":
    main()
