from dataclasses import dataclass
from typing import Optional

from .ace_provider import SemanticSearchSpaceGenerator
from .canonicalizer import Canonicalizer
from .decision_extractor import DecisionExtractor
from .semantic_types import LexicalContext, PipelineDiagnostics, SemanticDecisionPoint


@dataclass
class SemanticPipelineConfig:
    max_candidates: int = 16


class SemanticDecisionPipeline:
    """
    End-to-end semantic pipeline:
    analyses -> local semantic facts -> canonical decision candidates.
    """

    def __init__(
        self,
        search_space: Optional[SemanticSearchSpaceGenerator] = None,
        extractor: Optional[DecisionExtractor] = None,
        canonicalizer: Optional[Canonicalizer] = None,
        config: Optional[SemanticPipelineConfig] = None,
    ):
        self.search_space = search_space or SemanticSearchSpaceGenerator()
        self.extractor = extractor or DecisionExtractor()
        self.canonicalizer = canonicalizer or Canonicalizer()
        self.config = config or SemanticPipelineConfig()

    def build_decision_point(self, ctx: LexicalContext) -> SemanticDecisionPoint:
        analyses = self.search_space.enumerate_analyses(ctx)
        facts = self.extractor.extract_decision_facts(analyses, ctx)
        candidates = self.canonicalizer.canonicalize(
            facts,
            ctx,
            max_candidates=self.config.max_candidates,
        )
        source = "fallback" if any(a.metadata.get("source") == "fallback" for a in analyses) else "ace"
        diag = PipelineDiagnostics(
            source=source,
            ace_enabled=self.search_space.ace_enabled,
            used_fallback=source == "fallback",
            num_analyses=len(analyses),
            num_facts=len(facts),
            num_candidates=len(candidates),
            notes={
                "sentence_id": ctx.sentence_id,
                "search_space": self.search_space.status(),
            },
        )
        return SemanticDecisionPoint(
            context=ctx,
            analyses=analyses,
            facts=facts,
            candidates=candidates,
            diagnostics=diag,
        )
