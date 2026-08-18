#!/usr/bin/env python3
"""Export leakage-reduced PMB JSONL splits for paper protocols."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple


def normalize_for_overlap(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if line:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError(f"{path}:{lineno} is not a JSON object")
                rows.append(obj)
    return rows


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    tmp_path.replace(path)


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def row_keys(row: Dict[str, Any], key_types: Iterable[str]) -> Set[Tuple[str, str]]:
    keys: Set[Tuple[str, str]] = set()
    for kind in key_types:
        if kind == "sid":
            val = str(row.get("sid", "")).strip()
        elif kind == "normalized_text":
            val = normalize_for_overlap(
                row.get("raw_text", row.get("sentence", row.get("raw", row.get("text", ""))))
            )
        elif kind == "source_file":
            val = str(row.get("source_file", "")).strip()
        else:
            raise ValueError(f"Unsupported key type: {kind}")
        if val:
            keys.add((kind, val))
    return keys


def split_key_stats(rows: Sequence[Dict[str, Any]], key_types: Sequence[str]) -> Dict[str, Any]:
    observed: Dict[str, List[str]] = {kind: [] for kind in key_types}
    missing: Counter[str] = Counter()
    for row in rows:
        by_kind = {kind: value for kind, value in row_keys(row, key_types)}
        for kind in key_types:
            value = by_kind.get(kind, "")
            if value:
                observed[kind].append(value)
            else:
                missing[kind] += 1
    return {
        "missing_key_rows": dict(missing),
        "duplicate_key_rows": {
            kind: int(max(0, len(values) - len(set(values))))
            for kind, values in observed.items()
        },
        "unique_keys": {kind: int(len(set(values))) for kind, values in observed.items()},
    }


def split_pair_overlaps(
    kept: Dict[str, List[Dict[str, Any]]],
    key_types: Sequence[str],
) -> Dict[str, Dict[str, int]]:
    keys_by_split: Dict[str, Dict[str, Set[str]]] = {}
    for split, rows in kept.items():
        by_kind: Dict[str, Set[str]] = {kind: set() for kind in key_types}
        for row in rows:
            for kind, value in row_keys(row, key_types):
                by_kind.setdefault(kind, set()).add(value)
        keys_by_split[split] = by_kind

    pairs = [("train", "dev"), ("train", "test"), ("dev", "test")]
    return {
        kind: {
            f"{a}_{b}": int(len(keys_by_split.get(a, {}).get(kind, set()) & keys_by_split.get(b, {}).get(kind, set())))
            for a, b in pairs
        }
        for kind in key_types
    }


def export_disjoint_splits(
    train_path: Path,
    dev_path: Path,
    test_path: Path,
    out_dir: Path,
    key_types: Sequence[str],
) -> Dict[str, Any]:
    raw = {
        "test": read_jsonl(test_path),
        "dev": read_jsonl(dev_path),
        "train": read_jsonl(train_path),
    }
    input_paths = {"train": train_path, "dev": dev_path, "test": test_path}
    kept: Dict[str, List[Dict[str, Any]]] = {}
    dropped: Dict[str, List[Dict[str, Any]]] = {}
    drop_reasons: Dict[str, Counter[str]] = {}
    occupied_prior: Set[Tuple[str, str]] = set()

    # Preserve the final evaluation split first. Dev is then kept disjoint from
    # test; train is kept disjoint from both held-out splits.
    for split in ("test", "dev", "train"):
        split_kept: List[Dict[str, Any]] = []
        split_dropped: List[Dict[str, Any]] = []
        reasons: Counter[str] = Counter()
        split_new_keys: Set[Tuple[str, str]] = set()
        for row in raw[split]:
            keys = row_keys(row, key_types)
            conflicts = keys & (occupied_prior | split_new_keys)
            if conflicts:
                split_dropped.append(row)
                for kind, _ in conflicts:
                    reasons[kind] += 1
                continue
            split_kept.append(row)
            split_new_keys.update(keys)
        kept[split] = split_kept
        dropped[split] = split_dropped
        drop_reasons[split] = reasons
        occupied_prior.update(split_new_keys)

    # Write in conventional train/dev/test layout even though test was
    # processed first for leakage protection.
    for split in ("train", "dev", "test"):
        write_jsonl(out_dir / f"{split}.jsonl", kept[split])
    subset_env = "\n".join(
        [
            f'export PMB_TRAIN_PATH="{(out_dir / "train.jsonl").resolve()}"',
            f'export PMB_DEV_PATH="{(out_dir / "dev.jsonl").resolve()}"',
            f'export PMB_TEST_PATH="{(out_dir / "test.jsonl").resolve()}"',
            "",
        ]
    )
    write_text_atomic(out_dir / "configs" / "subset.env", subset_env)
    post_export_stats = {
        split: split_key_stats(kept[split], key_types)
        for split in ("train", "dev", "test")
    }
    post_export_overlap = split_pair_overlaps(kept, key_types)

    manifest = {
        "policy": "protect test, then dev, then train; keep first row for each selected key and drop later rows that duplicate protected or same-split keys",
        "key_types": list(key_types),
        "inputs": {
            split: {
                "path": str(path),
                "sha256": sha256_file(path),
                "rows": len(raw[split]),
            }
            for split, path in input_paths.items()
        },
        "outputs": {
            split: {
                "path": str(out_dir / f"{split}.jsonl"),
                "sha256": sha256_file(out_dir / f"{split}.jsonl"),
                "rows": len(kept[split]),
                "dropped_rows": len(dropped[split]),
                "drop_reasons": dict(drop_reasons[split]),
            }
            for split in ("train", "dev", "test")
        },
        "subset_env": str(out_dir / "configs" / "subset.env"),
        "post_export_key_stats": post_export_stats,
        "post_export_overlap": post_export_overlap,
        "paper_readiness_flags": {
            "has_selected_key_overlap": any(
                count > 0
                for by_pair in post_export_overlap.values()
                for count in by_pair.values()
            ),
            "has_selected_key_duplicates": any(
                count > 0
                for split_stats in post_export_stats.values()
                for count in (split_stats.get("duplicate_key_rows", {}) or {}).values()
            ),
            "has_missing_selected_keys": any(
                count > 0
                for split_stats in post_export_stats.values()
                for count in (split_stats.get("missing_key_rows", {}) or {}).values()
            ),
        },
    }
    write_json_atomic(out_dir / "manifest.json", manifest)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export disjoint PMB paper splits.")
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--dev", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument(
        "--key",
        dest="keys",
        action="append",
        choices=("sid", "normalized_text", "source_file"),
        default=None,
        help="Overlap key to enforce. Repeatable. Default: sid + normalized_text.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    keys = args.keys or ["sid", "normalized_text"]
    manifest = export_disjoint_splits(args.train, args.dev, args.test, args.out_dir, keys)
    print(json.dumps(manifest["outputs"], ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
