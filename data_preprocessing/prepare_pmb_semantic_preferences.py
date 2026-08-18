#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple


ID_RE = re.compile(r"^p\d{2}/d\d{4}$")
CONCEPT_RE = re.compile(r"^[A-Za-z0-9_-]+\.(n|v|a|r|s)\.\d{2}$")
OFFSET_RE = re.compile(r"^[+\-<>]\d+$")

NON_SEMANTIC_REL = {
    "NEGATION",
    "CONTRAST",
    "ELABORATION",
    "CONTINUATION",
    "CONSEQUENCE",
    "COMMENTARY",
    "NECESSITY",
    "POSSIBILITY",
    "CONJUNCTION",
    "DISJUNCTION",
    "EQU",
    "NEQ",
    "TPR",
    "TSU",
    "TIN",
    "TAB",
    "TCT",
    "MOR",
    "LES",
    "APX",
}

DEFAULT_LANGS = ("en", "de", "it", "nl")
DEFAULT_VARIANTS = {
    "train": {"gold", "silver", "bronze", "copper"},
    "dev": {"standard"},
    "test": {"standard", "long"},
}


@dataclass
class PMBBlock:
    doc_id: str
    raw: str
    sbn: str


@dataclass
class SemanticPreferenceRow:
    sid: str
    V: str
    N1: str
    P: str
    N2: str
    att: str
    language: str
    split: str
    split_variant: str
    raw_text: str
    sbn_text: str
    semantic_relation: str
    semantic_anchor: str
    semantic_target: str
    source_file: str
    decision_type: str = "semantic_attachment"
    stage: str = "sequential_lambda_drt_pmb"
    dataset: str = "pmb"


@dataclass
class Concept:
    concept_idx: int
    token_idx: int
    token: str
    pos: str


@dataclass
class Edge:
    relation: str
    anchor_idx: int
    target_idx: Optional[int]


def _lemma_from_concept(token: str) -> str:
    if not token:
        return "entity"
    if "." not in token:
        return _normalize_lex(token)
    return _normalize_lex(token.split(".", 1)[0])


def _normalize_lex(text: str) -> str:
    s = text.strip().strip('"').strip("'").lower()
    s = re.sub(r"[^a-z0-9_]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "entity"


def _normalize_relation(relation: str) -> str:
    rel = relation.strip()
    if rel.lower().endswith("_rel"):
        rel = rel[: -len("_rel")]
    return _normalize_lex(rel)


def _is_semantic_relation(rel: str) -> bool:
    if rel.endswith("_rel"):
        return True
    if not rel:
        return False
    if rel in NON_SEMANTIC_REL:
        return False
    return rel[0].isupper()


def parse_split_blocks(path: Path) -> Iterator[PMBBlock]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    i = 0
    n = len(lines)
    while i < n:
        while i < n and not lines[i].strip():
            i += 1
        if i >= n:
            break
        if not ID_RE.match(lines[i].strip()):
            i += 1
            continue
        if i + 2 >= n:
            break
        sid = lines[i].strip()
        raw = lines[i + 1].strip()
        sbn = lines[i + 2].strip()
        i += 3
        if not raw or not sbn:
            continue
        yield PMBBlock(doc_id=sid, raw=raw, sbn=sbn)


def _extract_concepts(tokens: List[str]) -> List[Concept]:
    out: List[Concept] = []
    for tok_idx, tok in enumerate(tokens):
        m = CONCEPT_RE.match(tok)
        if not m:
            continue
        out.append(Concept(concept_idx=len(out), token_idx=tok_idx, token=tok, pos=m.group(1)))
    return out


def _extract_edges(tokens: List[str], concepts: List[Concept]) -> List[Edge]:
    edges: List[Edge] = []
    if not concepts:
        return edges
    for idx, c in enumerate(concepts):
        span_end = concepts[idx + 1].token_idx if idx + 1 < len(concepts) else len(tokens)
        j = c.token_idx + 1
        while j + 1 <= span_end - 1:
            rel = tokens[j]
            nxt = tokens[j + 1] if j + 1 < span_end else ""
            if OFFSET_RE.match(nxt):
                try:
                    m = nxt[0]
                    val = int(nxt[1:])
                    offset = val if m in {"+", "<"} else -val
                    t_idx = c.concept_idx + offset
                except Exception:
                    t_idx = None
                if t_idx is not None and (t_idx < 0 or t_idx >= len(concepts)):
                    t_idx = None
                edges.append(Edge(relation=rel, anchor_idx=c.concept_idx, target_idx=t_idx))
                j += 2
            else:
                j += 1
    return edges


def _pick_edge(edges: List[Edge]) -> Optional[Edge]:
    if not edges:
        return None
    valid = [e for e in edges if e.target_idx is not None]
    if not valid:
        return None
    prep_like = [e for e in valid if e.relation.endswith("_rel")]
    if prep_like:
        return prep_like[0]
    semantic_rel = [e for e in valid if _is_semantic_relation(e.relation)]
    if semantic_rel:
        return semantic_rel[0]
    return valid[0]


def _first_by_pos(concepts: List[Concept], pos: str) -> Optional[Concept]:
    for c in concepts:
        if c.pos == pos:
            return c
    return None


def build_row(
    block: PMBBlock,
    language: str,
    split: str,
    variant: str,
    source_file: str,
) -> Tuple[Optional[SemanticPreferenceRow], str]:
    tokens = block.sbn.split()
    concepts = _extract_concepts(tokens)
    if not concepts:
        return None, "no_concepts"

    edges = _extract_edges(tokens, concepts)
    picked = _pick_edge(edges)

    first_v = _first_by_pos(concepts, "v")
    first_n = _first_by_pos(concepts, "n")

    if picked is None:
        anchor = first_v or first_n or concepts[0]
        target = first_n or (concepts[1] if len(concepts) > 1 else concepts[0])
        relation = "rel"
    else:
        anchor = concepts[picked.anchor_idx]
        target = concepts[picked.target_idx] if picked.target_idx is not None else None
        relation = picked.relation

    att = "V" if anchor.pos == "v" else "N"
    v_seed = anchor if anchor.pos == "v" else (first_v or anchor)
    n_seed = anchor if anchor.pos != "v" else (first_n or anchor)
    n2_seed = target or first_n or (concepts[1] if len(concepts) > 1 else anchor)

    row = SemanticPreferenceRow(
        sid=block.doc_id,
        V=_lemma_from_concept(v_seed.token),
        N1=_lemma_from_concept(n_seed.token),
        P=_normalize_relation(relation),
        N2=_lemma_from_concept(n2_seed.token),
        att=att,
        language=language,
        split=split,
        split_variant=variant,
        raw_text=block.raw,
        sbn_text=block.sbn,
        semantic_relation=relation,
        semantic_anchor=anchor.token,
        semantic_target=n2_seed.token,
        source_file=source_file,
    )
    return row, "ok"


def iter_split_files(
    pmb_root: Path,
    languages: Iterable[str],
    variants_by_split: Dict[str, set],
) -> Iterator[Tuple[str, str, str, Path]]:
    split_root = pmb_root / "split"
    for lang in sorted(languages):
        for split in ("train", "dev", "test"):
            lang_split = split_root / lang / split
            if not lang_split.exists():
                continue
            for path in sorted(lang_split.glob("*.sbn")):
                variant = path.stem
                if variant not in variants_by_split.get(split, set()):
                    continue
                yield lang, split, variant, path


def build_outputs(
    pmb_root: Path,
    out_dir: Path,
    languages: Iterable[str],
    variants_by_split: Dict[str, set],
    max_per_file: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths = {
        "train": out_dir / "train.jsonl",
        "dev": out_dir / "dev.jsonl",
        "test": out_dir / "test.jsonl",
    }
    for p in out_paths.values():
        p.write_text("", encoding="utf-8")

    kept = Counter()
    dropped = Counter()
    by_lang_variant = Counter()
    blocks_seen = Counter()

    writers = {
        split: out_paths[split].open("a", encoding="utf-8")
        for split in ("train", "dev", "test")
    }
    try:
        for lang, split, variant, path in iter_split_files(pmb_root, languages, variants_by_split):
            rel = str(path.relative_to(pmb_root))
            local_kept = 0
            for block in parse_split_blocks(path):
                blocks_seen[(lang, split, variant)] += 1
                row, reason = build_row(
                    block=block,
                    language=lang,
                    split=split,
                    variant=variant,
                    source_file=rel,
                )
                if row is None:
                    dropped[reason] += 1
                    continue
                if max_per_file > 0 and local_kept >= max_per_file:
                    break
                writers[split].write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
                local_kept += 1
                kept[split] += 1
                by_lang_variant[(lang, split, variant)] += 1
    finally:
        for f in writers.values():
            f.close()

    stats = {
        "pmb_root": str(pmb_root),
        "output_dir": str(out_dir),
        "kept_rows": dict(kept),
        "dropped_reasons": dict(dropped),
        "seen_blocks": {
            f"{k[0]}/{k[1]}/{k[2]}": v for k, v in sorted(blocks_seen.items())
        },
        "kept_by_language_variant": {
            f"{k[0]}/{k[1]}/{k[2]}": v for k, v in sorted(by_lang_variant.items())
        },
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[PMB] Finished conversion")
    print(f"[PMB] train rows: {kept.get('train', 0)}")
    print(f"[PMB] dev rows  : {kept.get('dev', 0)}")
    print(f"[PMB] test rows : {kept.get('test', 0)}")
    if dropped:
        print(f"[PMB] dropped    : {sum(dropped.values())} ({dict(dropped)})")
    print(f"[PMB] outputs    : {out_paths['train']}, {out_paths['dev']}, {out_paths['test']}")
    print(f"[PMB] stats      : {out_dir / 'stats.json'}")


def parse_csv_set(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert PMB split .sbn files to model-ready semantic preference JSONL.")
    parser.add_argument("--pmb-root", type=str, default="datalake/pmb-5.1.0")
    parser.add_argument("--out-dir", type=str, default="artifacts/pmb_semantic_preference")
    parser.add_argument("--languages", type=str, default="en,de,it,nl")
    parser.add_argument("--train-variants", type=str, default="gold,silver,bronze,copper")
    parser.add_argument("--dev-variants", type=str, default="standard")
    parser.add_argument("--test-variants", type=str, default="standard,long")
    parser.add_argument("--max-per-file", type=int, default=0, help="Optional cap per split file for smoke runs.")
    args = parser.parse_args()

    pmb_root = Path(args.pmb_root)
    if not pmb_root.exists():
        raise FileNotFoundError(f"PMB root not found: {pmb_root}")

    languages = parse_csv_set(args.languages) or list(DEFAULT_LANGS)
    variants_by_split = {
        "train": set(parse_csv_set(args.train_variants)) or set(DEFAULT_VARIANTS["train"]),
        "dev": set(parse_csv_set(args.dev_variants)) or set(DEFAULT_VARIANTS["dev"]),
        "test": set(parse_csv_set(args.test_variants)) or set(DEFAULT_VARIANTS["test"]),
    }

    build_outputs(
        pmb_root=pmb_root,
        out_dir=Path(args.out_dir),
        languages=languages,
        variants_by_split=variants_by_split,
        max_per_file=max(0, int(args.max_per_file)),
    )


if __name__ == "__main__":
    main()
