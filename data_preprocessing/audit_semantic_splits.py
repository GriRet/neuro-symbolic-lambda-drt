#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


CONCEPT_RE = re.compile(r"^[A-Za-z0-9_-]+\.(n|v|a|r|s)\.\d{2}$")
OFFSET_RE = re.compile(r"^[+\-<>]\d+$")

SCOPE_REL = {"NEGATION", "NECESSITY", "POSSIBILITY", "CONJUNCTION", "DISJUNCTION"}
DISCOURSE_REL = {"CONTRAST", "ELABORATION", "CONTINUATION", "CONSEQUENCE", "COMMENTARY"}
ANAPHORA_REL = {"ANA"}
TEMPORAL_REL = {"Time", "Start", "Finish", "Duration", "TPR", "TSU", "TIN", "TAB", "TCT"}
MODIFIER_REL = {"AttributeOf", "Attribute", "Degree", "Manner", "Colour", "Title", "Order"}
ARG_REL = {
    "Agent",
    "Theme",
    "Patient",
    "Experiencer",
    "Stimulus",
    "Recipient",
    "Beneficiary",
    "Causer",
    "Co-Agent",
    "Co-Theme",
    "Pivot",
    "Topic",
    "Source",
    "Destination",
    "Instrument",
    "Goal",
    "Path",
    "Location",
    "Value",
    "Quantity",
    "Result",
    "Creator",
    "User",
    "PartOf",
    "Of",
    "Role",
    "Sub",
    "SubOf",
    "ContentOf",
}
NON_SEM_REL = {"EQU", "NEQ", "MOR", "LES", "APX"}


def normalize_symbol(text: str, fallback: str) -> str:
    s = "".join(ch.lower() if (ch.isalnum() or ch == "_") else "_" for ch in str(text))
    while "__" in s:
        s = s.replace("__", "_")
    s = s.strip("_")
    return s or fallback


def relation_family(rel: str) -> str:
    if rel in SCOPE_REL:
        return "scope_disambiguation"
    if rel in DISCOURSE_REL:
        return "discourse_relation"
    if rel in ANAPHORA_REL:
        return "anaphora_resolution"
    if rel in TEMPORAL_REL:
        return "temporal_attachment"
    if rel in MODIFIER_REL:
        return "modifier_attachment"
    if rel in ARG_REL:
        return "argument_structure"
    if rel.endswith("_rel"):
        return "prepositional_attachment"
    return "semantic_relation"


def is_semantic_relation(rel: str) -> bool:
    if rel.endswith("_rel"):
        return True
    if not rel or rel in NON_SEM_REL:
        return False
    return rel[0].isupper()


def offset_to_delta(token: str) -> Optional[int]:
    if not token or token[0] not in {"+", "-", "<", ">"}:
        return None
    try:
        v = int(token[1:])
    except Exception:
        return None
    if token[0] in {"+", "<"}:
        return v
    return -v


def parse_sbn_graph(sbn_text: str) -> Tuple[List[Tuple[int, int, str, str]], List[Tuple[int, int, str, str]]]:
    """
    Returns:
      concepts: (cid, token_idx, token, pos)
      edges: (src_cid, tgt_cid, relation, family)
    """
    tokens = sbn_text.split()
    concepts: List[Tuple[int, int, str, str]] = []
    for tok_idx, tok in enumerate(tokens):
        m = CONCEPT_RE.match(tok)
        if m:
            concepts.append((len(concepts), tok_idx, tok, m.group(1)))

    edges: List[Tuple[int, int, str, str]] = []
    for i, (cid, token_idx, _, _) in enumerate(concepts):
        span_end = concepts[i + 1][1] if i + 1 < len(concepts) else len(tokens)
        j = token_idx + 1
        while j + 1 <= span_end - 1:
            rel = tokens[j]
            nxt = tokens[j + 1]
            if OFFSET_RE.match(nxt):
                delta = offset_to_delta(nxt)
                if delta is not None:
                    tgt = cid + delta
                    if 0 <= tgt < len(concepts) and is_semantic_relation(rel):
                        edges.append((cid, tgt, rel, relation_family(rel)))
                j += 2
            else:
                j += 1
    return concepts, edges


def iter_jsonl(path: Path) -> Iterable[Dict[str, object]]:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def overlap_size(a: set, b: set) -> int:
    return len(a.intersection(b))


def audit_semantic_jsonl(train_path: Path, dev_path: Path, test_path: Path) -> None:
    split_paths = {"train": train_path, "dev": dev_path, "test": test_path}

    split_docs: Dict[str, List[Dict[str, object]]] = {}
    for split, path in split_paths.items():
        split_docs[split] = list(iter_jsonl(path))

    for split in ("train", "dev", "test"):
        print(f"[{split}] docs={len(split_docs[split])}")

    # Leakage checks
    def key_sid(doc: Dict[str, object]) -> Tuple[str, str]:
        return (str(doc.get("language", "")), str(doc.get("sid", "")))

    def key_raw(doc: Dict[str, object]) -> Tuple[str, str]:
        return (str(doc.get("language", "")), normalize_symbol(str(doc.get("raw_text", "")), ""))

    def key_sbn(doc: Dict[str, object]) -> Tuple[str, str]:
        return (str(doc.get("language", "")), str(doc.get("sbn_text", "")))

    for name, fn in [("language+sid", key_sid), ("language+raw_text", key_raw), ("language+sbn_text", key_sbn)]:
        tr = {fn(x) for x in split_docs["train"]}
        dv = {fn(x) for x in split_docs["dev"]}
        te = {fn(x) for x in split_docs["test"]}
        print(f"[overlap:{name}] train∩dev={overlap_size(tr, dv)} train∩test={overlap_size(tr, te)} dev∩test={overlap_size(dv, te)}")

    # Decision-family audit (full DRT notion)
    pos_counter = Counter()
    rel_counter = Counter()
    family_counter = Counter()
    intro_points = 0
    edge_points = 0
    docs = 0
    for split in ("train", "dev", "test"):
        for doc in split_docs[split]:
            sbn = str(doc.get("sbn_text", ""))
            concepts, edges = parse_sbn_graph(sbn)
            docs += 1
            intro_points += max(0, len(concepts) - 1)
            edge_points += max(0, len(edges) - 1)
            for _, _, _, pos in concepts:
                pos_counter[pos] += 1
            for _, _, rel, fam in edges:
                rel_counter[rel] += 1
                family_counter[fam] += 1

    print(f"[decision] docs={docs}")
    print(f"[decision] introduce_node_order_points={intro_points}")
    print(f"[decision] add_edge_order_points={edge_points}")
    print(f"[decision] total_ambiguous_points={intro_points + edge_points}")
    print(f"[decision] node_pos_counts={dict(pos_counter)}")
    print("[decision] family_counts:")
    for fam, c in family_counter.most_common():
        print(f"  {fam}: {c}")
    print("[decision] top_relations:")
    for rel, c in rel_counter.most_common(25):
        print(f"  {rel}: {c}")


def parse_pp_lines(path: Path) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 6:
                continue
            sid, v, n1, p, n2, att = parts
            out.append((sid, f"{v}\t{n1}\t{p}\t{n2}\t{att}"))
    return out


def audit_ppattach(train_path: Path, dev_path: Path, test_path: Path) -> None:
    tr = parse_pp_lines(train_path)
    dv = parse_pp_lines(dev_path)
    te = parse_pp_lines(test_path)
    tr_sid = {x[0] for x in tr}
    dv_sid = {x[0] for x in dv}
    te_sid = {x[0] for x in te}
    tr_row = set(tr)
    dv_row = set(dv)
    te_row = set(te)
    print(f"[ppattach] train={len(tr)} dev={len(dv)} test={len(te)}")
    print(f"[ppattach-overlap] sid train∩dev={len(tr_sid & dv_sid)} train∩test={len(tr_sid & te_sid)} dev∩test={len(dv_sid & te_sid)}")
    print(f"[ppattach-overlap] row train∩dev={len(tr_row & dv_row)} train∩test={len(tr_row & te_row)} dev∩test={len(dv_row & te_row)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit semantic split leakage and decision-family distribution.")
    parser.add_argument("--semantic-train", type=str, default="artifacts/pmb_semantic_preference/train.jsonl")
    parser.add_argument("--semantic-dev", type=str, default="artifacts/pmb_semantic_preference/dev.jsonl")
    parser.add_argument("--semantic-test", type=str, default="artifacts/pmb_semantic_preference/test.jsonl")
    parser.add_argument("--pp-train", type=str, default="datalake/ppattach/training")
    parser.add_argument("--pp-dev", type=str, default="datalake/ppattach/devset")
    parser.add_argument("--pp-test", type=str, default="datalake/ppattach/test")
    args = parser.parse_args()

    sem_train = Path(args.semantic_train)
    sem_dev = Path(args.semantic_dev)
    sem_test = Path(args.semantic_test)
    if sem_train.exists() and sem_dev.exists() and sem_test.exists():
        audit_semantic_jsonl(sem_train, sem_dev, sem_test)
    else:
        print("[semantic] missing one or more semantic jsonl files; skip.")

    pp_train = Path(args.pp_train)
    pp_dev = Path(args.pp_dev)
    pp_test = Path(args.pp_test)
    if pp_train.exists() and pp_dev.exists() and pp_test.exists():
        audit_ppattach(pp_train, pp_dev, pp_test)
    else:
        print("[ppattach] missing one or more files; skip.")


if __name__ == "__main__":
    main()
