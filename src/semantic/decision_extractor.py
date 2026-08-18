import re
from typing import Callable, List

from .semantic_types import LexicalContext, LocalSemanticFact, SemanticAnalysis


class DecisionExtractor:
    """
    Converts complete analyses into local semantic decision facts.

    Important:
    - We do NOT replay every parser-internal step.
    - We only extract linguistically meaningful decision points.
    """

    def __init__(self):
        self.handlers: List[Callable[[SemanticAnalysis, LexicalContext], List[LocalSemanticFact]]] = [
            self._extract_pp_attachment,
            self._extract_scope_disambiguation,
            self._extract_temporal_attachment,
            self._extract_modifier_attachment,
            self._extract_anaphora_resolution,
            self._extract_discourse_relation,
            self._extract_argument_structure,
            self._extract_prepositional_attachment,
        ]

    def register_handler(
        self,
        fn: Callable[[SemanticAnalysis, LexicalContext], List[LocalSemanticFact]],
    ) -> None:
        self.handlers.append(fn)

    def extract_decision_facts(
        self,
        analyses: List[SemanticAnalysis],
        ctx: LexicalContext,
    ) -> List[LocalSemanticFact]:
        facts: List[LocalSemanticFact] = []
        for ana in analyses:
            for handler in self.handlers:
                facts.extend(handler(ana, ctx))
        return facts

    def _extract_pp_attachment(
        self,
        ana: SemanticAnalysis,
        ctx: LexicalContext,
    ) -> List[LocalSemanticFact]:
        attach_head = self._infer_attach_head(ana)
        signature = f"pp:{ctx.prep_lex.lower()}->{attach_head}"
        return [
            LocalSemanticFact(
                decision_type="pp_attachment",
                attach_head=attach_head,
                signature=signature,
                evidence={
                    "analysis_id": ana.analysis_id,
                    "source": ana.metadata.get("source", "unknown"),
                    "derivation_rule": ana.derivation.get("rule", ""),
                    "score": ana.metadata.get("score"),
                    "tree_available": bool(ana.metadata.get("tree")),
                    "dmrs_available": bool(ana.metadata.get("dmrs")),
                },
            )
        ]

    @staticmethod
    def _signal_text(ana: SemanticAnalysis) -> str:
        rule = str(ana.derivation.get("rule", ""))
        tree = str(ana.metadata.get("tree", ""))
        raw = str(ana.metadata.get("raw", ""))
        dmrs = str(ana.metadata.get("dmrs", ""))
        return " ".join([rule, tree, raw, dmrs]).lower()

    def _extract_scope_disambiguation(
        self,
        ana: SemanticAnalysis,
        ctx: LexicalContext,
    ) -> List[LocalSemanticFact]:
        signal = self._signal_text(ana)
        ops = []
        for op in ("negation", "necessity", "possibility", "conjunction", "disjunction"):
            if op in signal:
                ops.append(op)
        if not ops:
            return []
        head = self._infer_attach_head(ana)
        return [
            LocalSemanticFact(
                decision_type="scope_disambiguation",
                attach_head=head,
                signature=f"scope:{op}->{head}",
                evidence={
                    "analysis_id": ana.analysis_id,
                    "source": ana.metadata.get("source", "unknown"),
                    "operator": op,
                },
            )
            for op in ops
        ]

    def _extract_temporal_attachment(
        self,
        ana: SemanticAnalysis,
        ctx: LexicalContext,
    ) -> List[LocalSemanticFact]:
        signal = self._signal_text(ana)
        has_temporal = any(
            x in signal
            for x in (
                " time ",
                "clocktime",
                "yearofcentury",
                "monthofyear",
                "dayofmonth",
                "tpr",
                "tsu",
                "tin",
                "tab",
                "tct",
                "start",
                "finish",
                "duration",
            )
        )
        if not has_temporal:
            return []
        head = self._infer_attach_head(ana)
        return [
            LocalSemanticFact(
                decision_type="temporal_attachment",
                attach_head=head,
                signature=f"time:attach->{head}",
                evidence={"analysis_id": ana.analysis_id, "source": ana.metadata.get("source", "unknown")},
            )
        ]

    def _extract_modifier_attachment(
        self,
        ana: SemanticAnalysis,
        ctx: LexicalContext,
    ) -> List[LocalSemanticFact]:
        signal = self._signal_text(ana)
        modifiers = []
        for rel in ("attributeof", "attribute", "degree", "manner", "colour", "color", "title", "order"):
            if rel in signal:
                modifiers.append(rel)
        if not modifiers:
            return []
        head = self._infer_attach_head(ana)
        return [
            LocalSemanticFact(
                decision_type="modifier_attachment",
                attach_head=head,
                signature=f"mod:{rel}->{head}",
                evidence={
                    "analysis_id": ana.analysis_id,
                    "source": ana.metadata.get("source", "unknown"),
                    "relation": rel,
                },
            )
            for rel in modifiers[:4]
        ]

    def _extract_anaphora_resolution(
        self,
        ana: SemanticAnalysis,
        ctx: LexicalContext,
    ) -> List[LocalSemanticFact]:
        signal = self._signal_text(ana)
        if " ana " not in f" {signal} " and "anaphora" not in signal:
            return []
        head = self._infer_attach_head(ana)
        return [
            LocalSemanticFact(
                decision_type="anaphora_resolution",
                attach_head=head,
                signature=f"ana:bind->{head}",
                evidence={"analysis_id": ana.analysis_id, "source": ana.metadata.get("source", "unknown")},
            )
        ]

    def _extract_discourse_relation(
        self,
        ana: SemanticAnalysis,
        ctx: LexicalContext,
    ) -> List[LocalSemanticFact]:
        signal = self._signal_text(ana)
        rels = []
        for rel in ("contrast", "elaboration", "continuation", "consequence", "commentary"):
            if rel in signal:
                rels.append(rel)
        if not rels:
            return []
        head = self._infer_attach_head(ana)
        return [
            LocalSemanticFact(
                decision_type="discourse_relation",
                attach_head=head,
                signature=f"disc:{rel}->{head}",
                evidence={
                    "analysis_id": ana.analysis_id,
                    "source": ana.metadata.get("source", "unknown"),
                    "relation": rel,
                },
            )
            for rel in rels
        ]

    def _extract_argument_structure(
        self,
        ana: SemanticAnalysis,
        ctx: LexicalContext,
    ) -> List[LocalSemanticFact]:
        signal = self._signal_text(ana)
        roles = []
        for role in ("agent", "theme", "patient", "experiencer", "stimulus", "recipient", "destination", "source", "instrument", "location"):
            if role in signal:
                roles.append(role)
        if not roles:
            return []
        head = self._infer_attach_head(ana)
        return [
            LocalSemanticFact(
                decision_type="argument_structure",
                attach_head=head,
                signature=f"arg:{role}->{head}",
                evidence={
                    "analysis_id": ana.analysis_id,
                    "source": ana.metadata.get("source", "unknown"),
                    "role": role,
                },
            )
            for role in roles[:4]
        ]

    def _extract_prepositional_attachment(
        self,
        ana: SemanticAnalysis,
        ctx: LexicalContext,
    ) -> List[LocalSemanticFact]:
        signal = self._signal_text(ana)
        rels = sorted(set(re.findall(r"\b([a-z0-9_]+_rel)\b", signal)))
        if not rels:
            return []
        head = self._infer_attach_head(ana)
        out: List[LocalSemanticFact] = []
        for rel in rels:
            stem = rel[: -len("_rel")]
            if stem in {"v", "n", "a", "r", "p"}:
                continue
            out.append(
                LocalSemanticFact(
                    decision_type="prepositional_attachment",
                    attach_head=head,
                    signature=f"prep:{stem}->{head}",
                    evidence={
                        "analysis_id": ana.analysis_id,
                        "source": ana.metadata.get("source", "unknown"),
                        "relation": rel,
                    },
                )
            )
        return out[:4]

    @staticmethod
    def _infer_attach_head(ana: SemanticAnalysis) -> str:
        # Preferred: metadata from parser adapter.
        meta_head = str(ana.metadata.get("attach_head", "")).upper()
        if meta_head in {"V", "N1"}:
            return meta_head

        # Fallback heuristic from derivation/tree labels.
        rule = str(ana.derivation.get("rule", "")).lower()
        tree = str(ana.metadata.get("tree", "")).lower()
        raw = str(ana.metadata.get("raw", "")).lower()
        signal = " ".join([rule, tree, raw])
        if "event" in signal or "vp" in signal or "verb" in signal:
            return "V"
        if "entity" in signal or "np" in signal or "noun" in signal:
            return "N1"

        # Conservative default.
        return "N1"
