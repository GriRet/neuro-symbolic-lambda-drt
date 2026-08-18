from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class LexicalContext:
    sentence_id: str
    verb_lex: str
    noun_lex: str
    prep_lex: str
    prep_obj_lex: str

    @property
    def surface(self) -> str:
        return f"{self.verb_lex} {self.noun_lex} {self.prep_lex} {self.prep_obj_lex}"


@dataclass
class SemanticAnalysis:
    analysis_id: str
    derivation: Dict[str, Any]
    mrs: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LocalSemanticFact:
    decision_type: str
    attach_head: str
    signature: str
    evidence: Dict[str, Any]


@dataclass
class DecisionCandidate:
    decision_type: str
    attach_head: str
    signature: str
    typed_signature: str
    semantic_form: str
    analyses: List[str]
    evidence: Dict[str, Any]


@dataclass
class PipelineDiagnostics:
    source: str
    ace_enabled: bool
    used_fallback: bool
    num_analyses: int
    num_facts: int
    num_candidates: int
    notes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SemanticDecisionPoint:
    context: LexicalContext
    analyses: List[SemanticAnalysis]
    facts: List[LocalSemanticFact]
    candidates: List[DecisionCandidate]
    diagnostics: PipelineDiagnostics

