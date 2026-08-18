#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List


def _read_nonempty_lines(path: Path) -> List[str]:
    rows: List[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip().lstrip("\ufeff")
            if line:
                rows.append(line)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deterministically sample a fixed number of non-empty rows from a JSONL file."
    )
    parser.add_argument("--input", required=True, help="Source JSONL path.")
    parser.add_argument("--output", required=True, help="Destination JSONL path.")
    parser.add_argument("--max-rows", type=int, required=True, help="Max sampled rows; <=0 keeps all rows.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    args = parser.parse_args()

    src = Path(args.input).resolve()
    dst = Path(args.output).resolve()
    rows = _read_nonempty_lines(src)
    total = len(rows)
    limit = int(args.max_rows)

    if limit <= 0 or limit >= total:
        sampled = rows
    else:
        rng = random.Random(int(args.seed))
        picked = sorted(rng.sample(range(total), limit))
        sampled = [rows[idx] for idx in picked]

    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        for line in sampled:
            f.write(line)
            f.write("\n")

    print(
        "[fixed_jsonl_sampler] "
        f"input={src} total_rows={total} sampled_rows={len(sampled)} "
        f"seed={int(args.seed)} output={dst}",
        flush=True,
    )


if __name__ == "__main__":
    main()
