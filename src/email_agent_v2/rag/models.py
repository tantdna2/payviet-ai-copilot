"""Retrieval contracts shared by serving and evaluation."""

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field, model_validator

from ..contracts import (
    Date, Digest, Domain, ID, Language, Positive, PrincipalFixture, SearchArgs,
    StrictModel, Timestamp,
)

Mode = Literal["bm25_naive", "bm25", "dense", "hybrid", "hybrid_rerank"]
MODES: tuple[Mode, ...] = ("bm25_naive", "bm25", "dense", "hybrid", "hybrid_rerank")
Backend = Literal["fixture", "local"]
AbstentionReason = Literal["no_eligible_candidates", "low_confidence", "conflicting_evidence"]
AccessLevel = Literal["public", "support", "supervisor"]
Branch = Literal["bm25", "dense", "ce"]


class CitationSpan(StrictModel, frozen=True):
    corpus_sha256: Digest
    doc_id: ID
    version: Positive
    section_id: ID
    clause_id: ID
    language: Language
    start_char: int
    end_char: int
    quote: str
    quote_sha256: Digest

    @property
    def parent(self) -> tuple[str, int, str]:
        return self.doc_id, self.version, self.clause_id


@dataclass(frozen=True, slots=True)
class PolicyChunk:
    chunk_id: str
    citation: CitationSpan
    family_id: str
    domain: Domain
    ordinal: int
    headings: tuple[str, ...]
    raw_clause: str
    retrieval_text: str
    doc_access_level: AccessLevel
    clause_access_level: AccessLevel
    tenant_scope: str | None
    status: str
    effective_from_ord: int
    effective_to_ord: int
    claim: tuple[str, str] | None

    @property
    def parent(self) -> tuple[str, int, str]:
        return self.citation.parent


class RetrievalRequest(StrictModel):
    args: SearchArgs
    principal: PrincipalFixture
    as_of: Date | Timestamp
    mode: Mode = "hybrid_rerank"
    top_k: Annotated[int, Field(ge=1, le=30)] = 5
    apply_abstention_guard: bool = True


class RankedClause(StrictModel):
    rank: Positive
    citation: CitationSpan
    branch_ranks: dict[Branch, Positive]
    branch_scores: dict[Branch, float]
    rrf_score: float | None = None
    access_level: AccessLevel | None = None


class RetrievalResponse(StrictModel):
    generation: ID
    mode: Mode
    ranked_clauses: list[RankedClause]
    citations: list[CitationSpan]
    abstained: bool
    abstention_reason: AbstentionReason | None = None

    @model_validator(mode="after")
    def check_evidence(self):
        if self.abstained:
            if not self.abstention_reason or self.ranked_clauses or self.citations:
                raise ValueError("abstention requires a reason and empty evidence")
        elif (self.abstention_reason or not self.ranked_clauses
              or [row.citation for row in self.ranked_clauses] != self.citations):
            raise ValueError("accepted ranked clauses require matching citations")
        return self


@dataclass(frozen=True, slots=True)
class AbstentionDiagnostic:
    ce_top1: float | None = None
    ce_z: float | None = None
    reason: AbstentionReason | None = None
    ce_candidates: int = 0


@dataclass(frozen=True, slots=True)
class RetrievalTrace:
    response: RetrievalResponse
    pre_guard: tuple[RankedClause, ...]
    diagnostic: AbstentionDiagnostic
