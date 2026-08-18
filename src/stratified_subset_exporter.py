#!/usr/bin/env python3
from __future__ import annotations

"""Export a PMB train subset with gold + hard + stratified non-gold rows."""

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, MutableMapping, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.hard_case_trainset_exporter import (  # noqa: E402
    _latest_guard_run,
    _read_ids,
    _write_jsonl,
)
from src.lambda_DRT import DATASET_PMB, resolve_data_paths  # noqa: E402


BucketKey = Tuple[str, str]


def _parse_line_meta(line: str) -> Dict[str, str]:
    try:
        obj = json.loads(line)
    except Exception:
        return {}
    variant = str(obj.get("split_variant") or "").strip().lower()
    if not variant:
        source_file = str(obj.get("source_file") or "").strip().replace("\\", "/")
        m = re.search(r"/train/([^/]+)\.sbn$", source_file)
        if m:
            variant = str(m.group(1)).strip().lower()
    return {
        "sid": str(obj.get("sid") or obj.get("sentence_id") or obj.get("id") or "").strip(),
        "variant": variant,
        "language": str(obj.get("language") or "").strip().lower(),
        "semantic_relation": str(obj.get("semantic_relation") or "").strip(),
    }


def _stable_seed(base_seed: int, label: str) -> int:
    raw = f"{int(base_seed)}::{label}".encode("utf-8", errors="ignore")
    return int(hashlib.sha256(raw).hexdigest()[:16], 16)


def _allocate_balanced_quotas(
    counts: Dict[BucketKey, int],
    target: int,
    seed: int,
) -> Dict[BucketKey, int]:
    total = sum(max(0, int(v)) for v in counts.values())
    target = max(0, min(int(target), int(total)))
    quotas: Dict[BucketKey, int] = {k: 0 for k, v in counts.items() if int(v) > 0}
    if target <= 0 or not quotas:
        return quotas

    order = list(quotas.keys())
    rng = random.Random(int(seed))
    rng.shuffle(order)
    remaining = target
    while remaining > 0:
        progressed = False
        for key in order:
            if quotas[key] >= int(counts.get(key, 0)):
                continue
            quotas[key] += 1
            remaining -= 1
            progressed = True
            if remaining <= 0:
                break
        if not progressed:
            break
    return quotas


def _reservoir_update(
    stores: MutableMapping[BucketKey, List[str]],
    seen: MutableMapping[BucketKey, int],
    rngs: MutableMapping[BucketKey, random.Random],
    key: BucketKey,
    quota: int,
    line: str,
    seed: int,
) -> None:
    if quota <= 0:
        return
    seen[key] = int(seen.get(key, 0)) + 1
    bucket = stores.setdefault(key, [])
    if len(bucket) < quota:
        bucket.append(line)
        return

    rng = rngs.get(key)
    if rng is None:
        rng = random.Random(_stable_seed(seed, f"{key[0]}::{key[1]}"))
        rngs[key] = rng
    pick = rng.randrange(int(seen[key]))
    if pick < quota:
        bucket[pick] = line


def _flatten_rows(rows_by_bucket: MutableMapping[BucketKey, List[str]]) -> List[str]:
    out: List[str] = []
    for key in sorted(rows_by_bucket.keys()):
        out.extend(rows_by_bucket[key])
    return out


def _count_by_language(lines: Iterable[str]) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for line in lines:
        meta = _parse_line_meta(line)
        counts[str(meta.get("language", "") or "unknown")] += 1
    return dict(sorted(counts.items()))


def _count_by_relation(lines: Iterable[str], top_k: int = 20) -> List[Tuple[str, int]]:
    counts: Counter[str] = Counter()
    for line in lines:
        meta = _parse_line_meta(line)
        counts[str(meta.get("semantic_relation", "") or "unknown")] += 1
    return counts.most_common(int(top_k))


def _resolve_run_name(args: argparse.Namespace) -> str:
    custom = str(getattr(args, "run_name", "") or "").strip()
    if custom:
        return custom
    return (
        f"pmb_subset_g{int(args.gold_target_rows)}_"
        f"s{int(args.silver_target_rows)}_"
        f"c{int(args.copper_target_rows)}_"
        f"b{int(args.bronze_target_rows)}_hardall_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )


def export(args: argparse.Namespace) -> Dict[str, object]:
    if str(args.dataset).strip().lower() != DATASET_PMB:
        raise ValueError("This exporter currently supports only dataset=pmb.")

    guard_base = Path(args.guard_base_dir).resolve()
    guard_run_dir = (
        Path(args.guard_run_dir).resolve()
        if str(args.guard_run_dir).strip()
        else _latest_guard_run(guard_base, DATASET_PMB)
    )
    hard_ids = _read_ids(guard_run_dir / "train.guard_hit.ids.txt")
    hard_set = set(hard_ids)
    if not hard_set:
        raise RuntimeError(f"No hard ids found in {guard_run_dir}")

    train_path, dev_path, test_path = resolve_data_paths(DATASET_PMB)
    train_path = Path(train_path).resolve()
    dev_path = Path(dev_path).resolve()
    test_path = Path(test_path).resolve()

    variant_targets = {
        "silver": max(0, int(args.silver_target_rows)),
        "copper": max(0, int(args.copper_target_rows)),
        "bronze": max(0, int(args.bronze_target_rows)),
    }

    gold_counts: DefaultDict[BucketKey, int] = defaultdict(int)
    variant_counts: Dict[str, DefaultDict[BucketKey, int]] = {
        variant: defaultdict(int) for variant in variant_targets
    }
    hard_lines: List[str] = []
    scan_rows = 0

    with train_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw if raw.endswith("\n") else raw + "\n"
            meta = _parse_line_meta(line)
            scan_rows += 1
            sid = str(meta.get("sid", ""))
            if sid in hard_set:
                hard_lines.append(line)
                continue

            variant = str(meta.get("variant", ""))
            bucket = (
                str(meta.get("language", "") or "unknown"),
                str(meta.get("semantic_relation", "") or "unknown"),
            )
            if variant == "gold":
                gold_counts[bucket] += 1
            elif variant in variant_counts:
                variant_counts[variant][bucket] += 1

    gold_quotas = _allocate_balanced_quotas(
        dict(gold_counts),
        target=int(args.gold_target_rows),
        seed=int(args.seed) + 11,
    )
    variant_quotas = {
        variant: _allocate_balanced_quotas(dict(counts), target=variant_targets[variant], seed=int(args.seed) + offset)
        for variant, counts, offset in (
            ("silver", variant_counts["silver"], 101),
            ("copper", variant_counts["copper"], 211),
            ("bronze", variant_counts["bronze"], 307),
        )
    }

    gold_rows_by_bucket: Dict[BucketKey, List[str]] = {}
    gold_seen: Dict[BucketKey, int] = {}
    gold_rngs: Dict[BucketKey, random.Random] = {}
    variant_rows_by_bucket: Dict[str, Dict[BucketKey, List[str]]] = {
        variant: {} for variant in variant_targets
    }
    variant_seen: Dict[str, Dict[BucketKey, int]] = {
        variant: {} for variant in variant_targets
    }
    variant_rngs: Dict[str, Dict[BucketKey, random.Random]] = {
        variant: {} for variant in variant_targets
    }

    with train_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw if raw.endswith("\n") else raw + "\n"
            meta = _parse_line_meta(line)
            sid = str(meta.get("sid", ""))
            if sid in hard_set:
                continue

            bucket = (
                str(meta.get("language", "") or "unknown"),
                str(meta.get("semantic_relation", "") or "unknown"),
            )
            variant = str(meta.get("variant", ""))
            if variant == "gold":
                quota = int(gold_quotas.get(bucket, 0))
                _reservoir_update(gold_rows_by_bucket, gold_seen, gold_rngs, bucket, quota, line, int(args.seed) + 11)
            elif variant in variant_quotas:
                quota = int(variant_quotas[variant].get(bucket, 0))
                _reservoir_update(
                    variant_rows_by_bucket[variant],
                    variant_seen[variant],
                    variant_rngs[variant],
                    bucket,
                    quota,
                    line,
                    int(args.seed) + {"silver": 101, "copper": 211, "bronze": 307}[variant],
                )

    sampled_gold_lines = _flatten_rows(gold_rows_by_bucket)
    sampled_silver_lines = _flatten_rows(variant_rows_by_bucket["silver"])
    sampled_copper_lines = _flatten_rows(variant_rows_by_bucket["copper"])
    sampled_bronze_lines = _flatten_rows(variant_rows_by_bucket["bronze"])

    train_lines = list(hard_lines) + sampled_gold_lines + sampled_silver_lines + sampled_copper_lines + sampled_bronze_lines
    rng = random.Random(int(args.seed) + 409)
    rng.shuffle(train_lines)

    out_root = Path(args.output_dir).resolve()
    run_dir = out_root / _resolve_run_name(args)
    subset_dir = run_dir / "subset"
    cfg_dir = run_dir / "configs"
    run_dir.mkdir(parents=True, exist_ok=True)
    subset_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir.mkdir(parents=True, exist_ok=True)

    train_n = _write_jsonl(subset_dir / "train.jsonl", train_lines)
    (subset_dir / "dev.jsonl").write_text(dev_path.read_text(encoding="utf-8", errors="ignore"), encoding="utf-8")
    (subset_dir / "test.jsonl").write_text(test_path.read_text(encoding="utf-8", errors="ignore"), encoding="utf-8")
    (run_dir / "hard_ids_all.txt").write_text("\n".join(sorted(hard_set)) + "\n", encoding="utf-8")

    subset_env = (
        "#!/usr/bin/env bash\n"
        'CFG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'RUN_DIR="$(cd "${CFG_DIR}/.." && pwd)"\n'
        'export PMB_TRAIN_PATH="${RUN_DIR}/subset/train.jsonl"\n'
        'export PMB_DEV_PATH="${RUN_DIR}/subset/dev.jsonl"\n'
        'export PMB_TEST_PATH="${RUN_DIR}/subset/test.jsonl"\n'
    )
    (cfg_dir / "subset.env").write_text(subset_env, encoding="utf-8")

    commands = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n\n"
        'CFG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'source "${CFG_DIR}/subset.env"\n'
        "python -m src.lambda_DRT --cmd build_cache --dataset pmb\n"
        "python -m src.lambda_DRT --cmd sft --dataset pmb\n"
        "python -m src.lambda_DRT --cmd grpo --dataset pmb --ref-best-dir <SFT_BEST_DIR>\n"
    )
    cmd_path = cfg_dir / "commands.sh"
    cmd_path.write_text(commands, encoding="utf-8")
    cmd_path.chmod(0o755)

    summary = {
        "created_at": datetime.now().isoformat(),
        "dataset": DATASET_PMB,
        "source": {
            "guard_run_dir": str(guard_run_dir),
            "train_path": str(train_path),
            "dev_path": str(dev_path),
            "test_path": str(test_path),
        },
        "scan_rows": {
            "train_total": int(scan_rows),
        },
        "sampling_targets_raw_rows": {
            "gold": int(args.gold_target_rows),
            "silver": int(args.silver_target_rows),
            "copper": int(args.copper_target_rows),
            "bronze": int(args.bronze_target_rows),
            "hard": "all",
        },
        "sampling_actual_raw_rows": {
            "gold": int(len(sampled_gold_lines)),
            "silver": int(len(sampled_silver_lines)),
            "copper": int(len(sampled_copper_lines)),
            "bronze": int(len(sampled_bronze_lines)),
            "hard": int(len(hard_lines)),
            "train_total": int(train_n),
        },
        "bucket_counts": {
            "gold_total_buckets": int(len(gold_counts)),
            "gold_sampled_buckets": int(sum(1 for v in gold_quotas.values() if int(v) > 0)),
            "silver_total_buckets": int(len(variant_counts["silver"])),
            "silver_sampled_buckets": int(sum(1 for v in variant_quotas["silver"].values() if int(v) > 0)),
            "copper_total_buckets": int(len(variant_counts["copper"])),
            "copper_sampled_buckets": int(sum(1 for v in variant_quotas["copper"].values() if int(v) > 0)),
            "bronze_total_buckets": int(len(variant_counts["bronze"])),
            "bronze_sampled_buckets": int(sum(1 for v in variant_quotas["bronze"].values() if int(v) > 0)),
        },
        "train_distribution": {
            "by_language": _count_by_language(train_lines),
            "top_relations": _count_by_relation(train_lines),
        },
        "paths": {
            "run_dir": str(run_dir),
            "subset_dir": str(subset_dir),
            "configs_dir": str(cfg_dir),
            "subset_env": str(cfg_dir / "subset.env"),
            "commands": str(cmd_path),
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = [
        "# Stratified PMB Train Subset",
        "",
        "This directory contains one PMB training subset:",
        "- `subset/train.jsonl`: all hard rows + sampled gold + sampled stratified non-gold rows",
        "- `subset/dev.jsonl`: original PMB dev split",
        "- `subset/test.jsonl`: original PMB test split",
        "",
        "Sampling policy:",
        f"- gold target rows: `{int(args.gold_target_rows)}`",
        f"- silver target rows: `{int(args.silver_target_rows)}`",
        f"- copper target rows: `{int(args.copper_target_rows)}`",
        f"- bronze target rows: `{int(args.bronze_target_rows)}`",
        "- hard rows: `all`",
        "- stratification keys: `language x semantic_relation` within each split_variant bucket",
        "",
        "Quick start:",
        "1. `source ./configs/subset.env`",
        "2. `python -m src.lambda_DRT --cmd build_cache --dataset pmb`",
        "3. `python -m src.lambda_DRT --cmd sft --dataset pmb`",
        "4. `python -m src.lambda_DRT --cmd grpo --dataset pmb --ref-best-dir <SFT_BEST_DIR>`",
    ]
    (run_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export a PMB stratified train subset for fast SFT/GRPO iteration.")
    p.add_argument("--dataset", type=str, default=DATASET_PMB, help="Only 'pmb' is supported now.")
    p.add_argument(
        "--guard-base-dir",
        type=str,
        default=str(REPO_ROOT / "artifacts" / "guard_hit_dataset"),
        help="Base directory containing guard-hit run folders.",
    )
    p.add_argument(
        "--guard-run-dir",
        type=str,
        default="",
        help="Specific guard-hit run directory. Empty means latest under guard-base-dir.",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "artifacts" / "train_subsets"),
        help="Export root directory.",
    )
    p.add_argument(
        "--run-name",
        type=str,
        default="",
        help="Optional fixed output folder name under --output-dir.",
    )
    p.add_argument("--gold-target-rows", type=int, default=5000)
    p.add_argument("--silver-target-rows", type=int, default=700)
    p.add_argument("--copper-target-rows", type=int, default=300)
    p.add_argument("--bronze-target-rows", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_parser().parse_args()
    summary = export(args)
    print("[done] stratified subset export complete.", flush=True)
    print(f"[done] run_dir={summary['paths']['run_dir']}", flush=True)
    print(f"[done] train_rows={summary['sampling_actual_raw_rows']['train_total']}", flush=True)
    print(f"[done] subset_env={summary['paths']['subset_env']}", flush=True)


if __name__ == "__main__":
    main()
