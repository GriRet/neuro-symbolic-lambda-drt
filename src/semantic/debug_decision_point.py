import argparse
import sys
from pathlib import Path

CUR_DIR = Path(__file__).resolve().parents[1]
if str(CUR_DIR) not in sys.path:
    sys.path.append(str(CUR_DIR))

from semantic import LexicalContext, SemanticDecisionPipeline


def load_pp_examples(path: Path, limit: int):
    out = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 6:
                continue
            sid, v, n1, p, n2, att = parts
            out.append((sid, v, n1, p, n2, att))
            if len(out) >= limit:
                break
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pp-path", type=str, required=True)
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    pipeline = SemanticDecisionPipeline()
    rows = load_pp_examples(Path(args.pp_path), limit=args.limit)
    for sid, v, n1, p, n2, att in rows:
        ctx = LexicalContext(
            sentence_id=sid,
            verb_lex=v,
            noun_lex=n1,
            prep_lex=p,
            prep_obj_lex=n2,
        )
        point = pipeline.build_decision_point(ctx)
        print("=" * 72)
        print(f"sid={sid} gold={att} source={point.diagnostics.source} candidates={len(point.candidates)}")
        for cand in point.candidates:
            print(
                f"  - {cand.signature} head={cand.attach_head} support={cand.evidence.get('support', 0)} "
                f"typed={cand.typed_signature}"
            )


if __name__ == "__main__":
    main()
