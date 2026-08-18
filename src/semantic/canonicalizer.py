from typing import Dict, List

from .semantic_types import DecisionCandidate, LexicalContext, LocalSemanticFact


class Canonicalizer:
    """
    Merge equivalent analyses by decision signature and reconstruct canonical action classes.
    """

    @staticmethod
    def _typed_signature_for(decision_type: str, attach_head: str) -> str:
        if decision_type == "pp_attachment":
            return "<ev,t> -> <ev,t>" if attach_head == "V" else "<e,t> -> <e,t>"
        if decision_type == "argument_structure":
            return "<e,e> -> t"
        if decision_type == "modifier_attachment":
            return "<e,e> -> t"
        if decision_type == "temporal_attachment":
            return "<ev,t> -> <ev,t>"
        if decision_type == "anaphora_resolution":
            return "<e,e> -> t"
        if decision_type == "scope_disambiguation":
            return "<t,t> -> <t,t>"
        if decision_type == "discourse_relation":
            return "<t,t> -> <t,t>"
        if decision_type == "prepositional_attachment":
            return "<e,e> -> t"
        if decision_type == "semantic_relation":
            return "<e,e> -> t"
        # Default conservative type.
        return "<e,t> -> <e,t>"

    @staticmethod
    def _to_lambda_drt(decision_type: str, attach_head: str, ctx: LexicalContext) -> str:
        if decision_type == "pp_attachment" and attach_head == "V":
            return (
                "lambda e. "
                f"{ctx.verb_lex}(e) and {ctx.prep_lex}_rel(e, {ctx.prep_obj_lex})"
            )
        if decision_type == "pp_attachment":
            return (
                "lambda x. "
                f"{ctx.noun_lex}(x) and {ctx.prep_lex}_rel(x, {ctx.prep_obj_lex})"
            )
        if decision_type == "argument_structure":
            return "lambda e x. role_rel(e, x)"
        if decision_type == "modifier_attachment":
            return "lambda h m. modifier_rel(h, m)"
        if decision_type == "temporal_attachment":
            return "lambda e. e and time_rel(e, t)"
        if decision_type == "anaphora_resolution":
            return "lambda x y. ana_rel(x, y)"
        if decision_type == "scope_disambiguation":
            return "lambda p q. scope_rel(p, q)"
        if decision_type == "discourse_relation":
            return "lambda p q. discourse_rel(p, q)"
        if decision_type == "prepositional_attachment":
            return "lambda h x. prep_rel(h, x)"
        if decision_type == "semantic_relation":
            return "lambda h x. rel(h, x)"
        return "lambda z. decision(z)"

    def canonicalize(
        self,
        facts: List[LocalSemanticFact],
        ctx: LexicalContext,
        max_candidates: int,
    ) -> List[DecisionCandidate]:
        by_sig: Dict[str, DecisionCandidate] = {}
        for fact in facts:
            if fact.signature not in by_sig:
                typed_signature = self._typed_signature_for(fact.decision_type, fact.attach_head)
                by_sig[fact.signature] = DecisionCandidate(
                    decision_type=fact.decision_type,
                    attach_head=fact.attach_head,
                    signature=fact.signature,
                    typed_signature=typed_signature,
                    semantic_form=self._to_lambda_drt(fact.decision_type, fact.attach_head, ctx),
                    analyses=[],
                    evidence={
                        "support": 0,
                        "prep_lex": ctx.prep_lex.lower(),
                        "sources": {},
                    },
                )
            by_sig[fact.signature].analyses.append(fact.evidence.get("analysis_id", ""))
            by_sig[fact.signature].evidence["support"] += 1
            src = str(fact.evidence.get("source", "unknown"))
            src_map = by_sig[fact.signature].evidence["sources"]
            src_map[src] = src_map.get(src, 0) + 1

        # Keep deterministic ordering for stable action IDs.
        out = sorted(
            by_sig.values(),
            key=lambda x: (-int(x.evidence.get("support", 0)), x.signature),
        )

        # Ensure at least two admissible candidates in stage-1 PP setting.
        if len(out) < 2:
            seen = {x.attach_head for x in out}
            if "N1" not in seen:
                out.append(
                    DecisionCandidate(
                        decision_type="pp_attachment",
                        attach_head="N1",
                        signature=f"pp:{ctx.prep_lex.lower()}->N1",
                        typed_signature="<e,t> -> <e,t>",
                        semantic_form=self._to_lambda_drt("pp_attachment", "N1", ctx),
                        analyses=[],
                        evidence={"support": 0, "prep_lex": ctx.prep_lex.lower()},
                    )
                )
            if "V" not in seen:
                out.append(
                    DecisionCandidate(
                        decision_type="pp_attachment",
                        attach_head="V",
                        signature=f"pp:{ctx.prep_lex.lower()}->V",
                        typed_signature="<ev,t> -> <ev,t>",
                        semantic_form=self._to_lambda_drt("pp_attachment", "V", ctx),
                        analyses=[],
                        evidence={"support": 0, "prep_lex": ctx.prep_lex.lower()},
                    )
                )

        return out[:max_candidates]
