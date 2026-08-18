#!/usr/bin/env python3
from __future__ import annotations
"""Export hard-only and mixed (normal+hard) PMB splits for SFT/GRPO training."""

import argparse
import json
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.lambda_DRT import DATASET_PMB, resolve_data_paths  # noqa: E402


def _load_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip().lstrip("\ufeff")
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _parse_sid_from_json_line(line: str) -> str:
    try:
        obj = json.loads(line)
    except Exception:
        return ""
    return str(obj.get("sid") or obj.get("sentence_id") or obj.get("id") or "").strip()


def _parse_split_variant_from_json_line(line: str) -> str:
    try:
        obj = json.loads(line)
    except Exception:
        return ""
    variant = str(obj.get("split_variant") or "").strip().lower()
    if variant:
        return variant
    source_file = str(obj.get("source_file") or "").strip().replace("\\", "/")
    if source_file:
        m = re.search(r"/train/([^/]+)\.sbn$", source_file)
        if m:
            return str(m.group(1)).strip().lower()
    return ""


def _parse_variant_allowlist(raw: str) -> List[str]:
    text = str(raw or "").strip()
    if not text:
        return []
    lowered = text.lower()
    if lowered in {"all", "*", "any"}:
        return []
    out: List[str] = []
    seen = set()
    for tok in text.split(","):
        v = tok.strip().lower()
        if not v or v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


def _latest_guard_run(base_dir: Path, dataset: str) -> Path:
    prefix = f"{dataset}_guard_hits_"
    cands = [p for p in base_dir.glob(f"{prefix}*") if p.is_dir()]
    if not cands:
        raise FileNotFoundError(f"No guard-hit run directory found under {base_dir} with prefix {prefix}")
    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0]


def _read_ids(path: Path) -> List[str]:
    out: List[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            sid = raw.strip()
            if sid:
                out.append(sid)
    return out


def _split_ids(
    ids: List[str],
    train_frac: float,
    dev_frac: float,
    test_frac: float,
    seed: int,
) -> Dict[str, str]:
    if not ids:
        return {}
    if train_frac <= 0 or dev_frac < 0 or test_frac < 0:
        raise ValueError("Fractions must be non-negative and train_frac > 0.")
    s = train_frac + dev_frac + test_frac
    if s <= 0:
        raise ValueError("Fractions sum must be > 0.")
    train_frac /= s
    dev_frac /= s
    test_frac /= s

    arr = sorted(set(ids))
    rng = random.Random(seed)
    rng.shuffle(arr)
    n = len(arr)
    n_train = max(1, int(round(n * train_frac)))
    n_dev = int(round(n * dev_frac))
    if n_train + n_dev > n - 1 and n > 2:
        n_dev = max(1, n - n_train - 1)
    n_test = max(0, n - n_train - n_dev)
    if n_test == 0 and n >= 3:
        if n_dev > 1:
            n_dev -= 1
        elif n_train > 1:
            n_train -= 1
        n_test = n - n_train - n_dev

    assign: Dict[str, str] = {}
    for sid in arr[:n_train]:
        assign[sid] = "train"
    for sid in arr[n_train : n_train + n_dev]:
        assign[sid] = "dev"
    for sid in arr[n_train + n_dev :]:
        assign[sid] = "test"
    return assign


def _write_jsonl(path: Path, rows: Iterable[str]) -> int:
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for line in rows:
            f.write(line)
            if not line.endswith("\n"):
                f.write("\n")
            n += 1
    return n


def _sample_rows(lines: List[str], target: int, seed: int, allow_repeat: bool) -> List[str]:
    total = len(lines)
    if total == 0 or target <= 0:
        return []

    target = int(target)
    if target >= total and not allow_repeat:
        return list(lines)

    rng = random.Random(int(seed))
    if target <= total:
        picked = set(rng.sample(range(total), target))
        return [line for i, line in enumerate(lines) if i in picked]

    out = list(lines)
    for _ in range(target - total):
        out.append(lines[rng.randrange(total)])
    return out


def _safe_rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except Exception:
        return str(path)


def _resolve_run_name(args: argparse.Namespace, stamp: str) -> str:
    custom = str(getattr(args, "run_name", "") or "").strip()
    if custom:
        return custom
    if bool(getattr(args, "mixed_normal_gold_only", False)):
        return f"pmb_gold_hard_{stamp}"
    return f"pmb_hardmix_{stamp}"


def export(args: argparse.Namespace) -> Dict:
    if args.dataset.strip().lower() != DATASET_PMB:
        raise ValueError("This exporter currently supports only dataset=pmb.")

    guard_base = Path(args.guard_base_dir).resolve()
    guard_run_dir = Path(args.guard_run_dir).resolve() if args.guard_run_dir else _latest_guard_run(guard_base, DATASET_PMB)
    hard_ids_path = guard_run_dir / "train.guard_hit.ids.txt"
    if not hard_ids_path.exists():
        raise FileNotFoundError(f"Missing hard id file: {hard_ids_path}")

    hard_ids = _read_ids(hard_ids_path)
    hard_set = set(hard_ids)
    if not hard_set:
        raise RuntimeError(f"No hard ids in: {hard_ids_path}")

    split_assign = _split_ids(
        ids=hard_ids,
        train_frac=float(args.hard_train_frac),
        dev_frac=float(args.hard_dev_frac),
        test_frac=float(args.hard_test_frac),
        seed=int(args.seed),
    )
    normal_variants = _parse_variant_allowlist(
        "gold" if bool(args.mixed_normal_gold_only) else str(args.mixed_normal_variants)
    )
    normal_variant_set = set(normal_variants)

    train_path, dev_path, test_path = resolve_data_paths(DATASET_PMB)
    train_path = Path(train_path).resolve()
    dev_path = Path(dev_path).resolve()
    test_path = Path(test_path).resolve()

    out_root = Path(args.output_dir).resolve()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = out_root / _resolve_run_name(args, stamp)
    hard_only_dir = run_dir / "hard_only"
    mixed_dir = run_dir / "mixed"
    cfg_dir = run_dir / "configs"
    run_dir.mkdir(parents=True, exist_ok=True)
    hard_only_dir.mkdir(parents=True, exist_ok=True)
    mixed_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir.mkdir(parents=True, exist_ok=True)

    # Preserve raw hard ids.
    (run_dir / "hard_ids_all.txt").write_text("\n".join(sorted(hard_set)) + "\n", encoding="utf-8")
    (run_dir / "hard_ids_split_assign.json").write_text(
        json.dumps(split_assign, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    hard_train_lines: List[str] = []
    hard_dev_lines: List[str] = []
    hard_test_lines: List[str] = []
    hard_all_lines: List[str] = []
    mixed_train_lines_normal: List[str] = []
    mixed_train_lines_hard_base: List[str] = []
    normal_rows_filtered_out_by_variant = 0
    normal_rows_unknown_variant = 0

    # Stream train and split by sid.
    total_train = 0
    kept_train = 0
    with train_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw if raw.endswith("\n") else raw + "\n"
            sid = _parse_sid_from_json_line(line)
            total_train += 1
            if sid in hard_set:
                part = split_assign.get(sid, "train")
                hard_all_lines.append(line)
                if part == "train":
                    hard_train_lines.append(line)
                    mixed_train_lines_hard_base.append(line)
                    kept_train += 1
                elif part == "dev":
                    hard_dev_lines.append(line)
                else:
                    hard_test_lines.append(line)
                continue
            if normal_variant_set:
                row_variant = _parse_split_variant_from_json_line(line)
                if not row_variant:
                    normal_rows_unknown_variant += 1
                if row_variant not in normal_variant_set:
                    normal_rows_filtered_out_by_variant += 1
                    continue
            mixed_train_lines_normal.append(line)
            kept_train += 1

    # hard_only split
    hard_only_train_n = _write_jsonl(hard_only_dir / "train.jsonl", hard_train_lines)
    hard_only_dev_n = _write_jsonl(hard_only_dir / "dev.jsonl", hard_dev_lines)
    hard_only_test_n = _write_jsonl(hard_only_dir / "test.jsonl", hard_test_lines)
    _write_jsonl(hard_only_dir / "all.jsonl", hard_all_lines)

    # mixed split: official dev/test unchanged, train = balanced normal + hard
    mixed_dev_text = dev_path.read_text(encoding="utf-8", errors="ignore")
    mixed_test_text = test_path.read_text(encoding="utf-8", errors="ignore")
    (mixed_dir / "dev.jsonl").write_text(mixed_dev_text, encoding="utf-8")
    (mixed_dir / "test.jsonl").write_text(mixed_test_text, encoding="utf-8")

    normal_total = len(mixed_train_lines_normal)
    hard_base_count = len(mixed_train_lines_hard_base)
    hard_target = int(args.mixed_hard_target_rows)
    if hard_target <= 0:
        hard_target = hard_base_count
    if hard_target <= 0:
        raise RuntimeError("No hard rows available in training split; cannot build mixed dataset.")

    mixed_hard_lines = _sample_rows(
        mixed_train_lines_hard_base,
        target=hard_target,
        seed=int(args.seed) + 17,
        allow_repeat=True,
    )

    ratio = max(0.0, float(args.mixed_normal_to_hard_ratio))
    normal_target = int(round(hard_target * ratio))
    if ratio > 0.0 and normal_target == 0:
        normal_target = 1
    mixed_normal_lines = _sample_rows(
        mixed_train_lines_normal,
        target=normal_target,
        seed=int(args.seed) + 101,
        allow_repeat=normal_target > normal_total,
    )

    mixed_train_path = mixed_dir / "train.jsonl"
    with mixed_train_path.open("w", encoding="utf-8") as f:
        for line in mixed_normal_lines:
            f.write(line)
        for line in mixed_hard_lines:
            f.write(line)

    normal_count = len(mixed_normal_lines)
    mixed_train_n = normal_count + len(mixed_hard_lines)
    mixed_hard_n = len(mixed_hard_lines)
    mixed_hard_rate = float(mixed_hard_n / max(1, mixed_train_n))
    normal_to_hard_actual = float(normal_count / max(1, mixed_hard_n))

    # Config files (no upload, local artifact only)
    mixed_env = (
        "#!/usr/bin/env bash\n"
        'CFG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'RUN_DIR="$(cd "${CFG_DIR}/.." && pwd)"\n'
        'export PMB_TRAIN_PATH="${RUN_DIR}/mixed/train.jsonl"\n'
        'export PMB_DEV_PATH="${RUN_DIR}/mixed/dev.jsonl"\n'
        'export PMB_TEST_PATH="${RUN_DIR}/mixed/test.jsonl"\n'
    )
    hard_env = (
        "#!/usr/bin/env bash\n"
        'CFG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'RUN_DIR="$(cd "${CFG_DIR}/.." && pwd)"\n'
        'export PMB_TRAIN_PATH="${RUN_DIR}/hard_only/train.jsonl"\n'
        'export PMB_DEV_PATH="${RUN_DIR}/hard_only/dev.jsonl"\n'
        'export PMB_TEST_PATH="${RUN_DIR}/hard_only/test.jsonl"\n'
    )
    (cfg_dir / "mixed.env").write_text(mixed_env, encoding="utf-8")
    (cfg_dir / "hard_only.env").write_text(hard_env, encoding="utf-8")

    commands = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n\n"
        'CFG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n\n'
        "# Mixed normal+hard training dataset\n"
        'source "${CFG_DIR}/mixed.env"\n'
        "# 1) read local dataset and build shared-point cache\n"
        "python -m src.lambda_DRT --cmd build_shared --dataset pmb\n"
        "# 2) build SFT/GRPO caches from latest matching shared cache\n"
        "python -m src.lambda_DRT --cmd build_sft_cache_from_shared --dataset pmb\n"
        "python -m src.lambda_DRT --cmd build_grpo_cache_from_shared --dataset pmb\n"
        "# 3) train\n"
        "python -m src.lambda_DRT --cmd sft --dataset pmb\n"
        "python -m src.lambda_DRT --cmd grpo --dataset pmb --ref-best-dir <SFT_BEST_DIR>\n\n"
        "# Hard-only training dataset\n"
        'source "${CFG_DIR}/hard_only.env"\n'
        "python -m src.lambda_DRT --cmd build_shared --dataset pmb\n"
        "python -m src.lambda_DRT --cmd build_sft_cache_from_shared --dataset pmb\n"
        "python -m src.lambda_DRT --cmd build_grpo_cache_from_shared --dataset pmb\n"
        "python -m src.lambda_DRT --cmd sft --dataset pmb\n"
        "python -m src.lambda_DRT --cmd grpo --dataset pmb --ref-best-dir <SFT_BEST_DIR>\n"
    )
    cmd_path = cfg_dir / "commands.sh"
    cmd_path.write_text(commands, encoding="utf-8")
    cmd_path.chmod(0o755)

    stats = {
        "created_at": datetime.now().isoformat(),
        "dataset": DATASET_PMB,
        "source": {
            "guard_run_dir": str(guard_run_dir),
            "train_path": str(train_path),
            "dev_path": str(dev_path),
            "test_path": str(test_path),
        },
        "scan_rows": {
            "train_total": int(total_train),
            "train_kept_after_filters": int(kept_train),
        },
        "hard_ids_total": len(hard_set),
        "hard_split_counts_by_sid": {
            "train": sum(1 for v in split_assign.values() if v == "train"),
            "dev": sum(1 for v in split_assign.values() if v == "dev"),
            "test": sum(1 for v in split_assign.values() if v == "test"),
        },
        "hard_only_rows": {
            "train": hard_only_train_n,
            "dev": hard_only_dev_n,
            "test": hard_only_test_n,
            "all": len(hard_all_lines),
        },
        "mixed_rows": {
            "train_total": mixed_train_n,
            "train_normal": normal_count,
            "train_normal_total_available": normal_total,
            "train_normal_variant_filter": sorted(normal_variant_set) if normal_variant_set else ["all"],
            "train_normal_rows_filtered_out_by_variant": int(normal_rows_filtered_out_by_variant),
            "train_normal_rows_unknown_variant": int(normal_rows_unknown_variant),
            "train_hard_base": hard_base_count,
            "train_hard_total": mixed_hard_n,
            "train_hard_rate": mixed_hard_rate,
            "train_normal_to_hard_ratio": normal_to_hard_actual,
        },
        "mixed_sampling_config": {
            "hard_target_rows_requested": int(args.mixed_hard_target_rows),
            "hard_target_rows_actual": int(mixed_hard_n),
            "hard_rows_available_base": int(hard_base_count),
            "hard_rows_repeated": int(max(0, mixed_hard_n - hard_base_count)),
            "normal_to_hard_ratio_target": float(args.mixed_normal_to_hard_ratio),
            "normal_rows_actual": int(normal_count),
            "normal_rows_available_pool": int(normal_total),
            "normal_rows_repeated": bool(normal_target > normal_total),
            "normal_variant_filter": sorted(normal_variant_set) if normal_variant_set else ["all"],
            "seed": int(args.seed),
        },
        "paths": {
            "run_dir": str(run_dir),
            "hard_only_dir": str(hard_only_dir),
            "mixed_dir": str(mixed_dir),
            "configs_dir": str(cfg_dir),
            "commands": str(cmd_path),
        },
    }

    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = [
        "# Hard-Case Trainset Export",
        "",
        "This directory contains two training-ready PMB datasets:",
        "- `hard_only/`: only guard-hit hard cases split into train/dev/test",
        "- `mixed/`: balanced normal + hard train set and original PMB dev/test",
        (
            f"- Mixed normal filter (split_variant): `{','.join(sorted(normal_variant_set))}`"
            if normal_variant_set
            else "- Mixed normal filter (split_variant): `all`"
        ),
        "",
        "Quick start:",
        "1. `source ./configs/mixed.env`",
        "2. `python -m src.lambda_DRT --cmd build_shared --dataset pmb`",
        "3. `python -m src.lambda_DRT --cmd build_sft_cache_from_shared --dataset pmb`",
        "4. `python -m src.lambda_DRT --cmd build_grpo_cache_from_shared --dataset pmb`",
        "5. `python -m src.lambda_DRT --cmd sft --dataset pmb`",
        "6. `python -m src.lambda_DRT --cmd grpo --dataset pmb --ref-best-dir <SFT_BEST_DIR>`",
        "",
        "No upload is performed by this exporter.",
    ]
    (run_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")

    return stats


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export hard-only and mixed PMB train splits from guard-hit IDs.")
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
        default=str(REPO_ROOT / "artifacts" / "hard_case_datasets"),
        help="Export root directory.",
    )
    p.add_argument(
        "--run-name",
        type=str,
        default="",
        help=(
            "Optional fixed output folder name under --output-dir. "
            "Example: pmb_gold_hard"
        ),
    )
    p.add_argument("--hard-train-frac", type=float, default=0.8)
    p.add_argument("--hard-dev-frac", type=float, default=0.1)
    p.add_argument("--hard-test-frac", type=float, default=0.1)
    p.add_argument(
        "--mixed-hard-target-rows",
        type=int,
        default=0,
        help=(
            "Target hard rows in mixed train. "
            "0 means use all available hard rows in hard-train split."
        ),
    )
    p.add_argument(
        "--mixed-normal-to-hard-ratio",
        type=float,
        default=1.0,
        help="Target normal:hard ratio for mixed train (default 1.0 => 1:1 balance).",
    )
    p.add_argument(
        "--mixed-normal-variants",
        type=str,
        default="",
        help=(
            "Comma-separated split_variant allowlist for normal (non-hard) mixed-train rows. "
            "Empty/all means keep all variants. Example: gold"
        ),
    )
    p.add_argument(
        "--mixed-normal-gold-only",
        action="store_true",
        help="Shortcut for --mixed-normal-variants gold.",
    )
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_parser().parse_args()
    stats = export(args)
    print("[done] hard-case dataset export complete.", flush=True)
    print(f"[done] run_dir={stats['paths']['run_dir']}", flush=True)
    print(f"[done] summary={Path(stats['paths']['run_dir']) / 'summary.json'}", flush=True)
    print(
        f"[done] mixed_train_hard_rate={stats['mixed_rows']['train_hard_rate']:.4%} "
        f"(hard_total={stats['mixed_rows']['train_hard_total']}, "
        f"train_total={stats['mixed_rows']['train_total']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
