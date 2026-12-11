"""Eligible clause retrieval, reciprocal rank fusion and verified evidence."""

import math
from collections import defaultdict

from .eligibility import EligibilitySpec
from .guard import PROMOTION_LOGIT, evaluate_evidence
from .models import AbstentionDiagnostic, RankedClause, RetrievalRequest, RetrievalResponse, RetrievalTrace
from .ranking import Hit, fusion_key, reciprocal_ranks, top_parents

LEXICAL_DEPTH = 30
HYBRID_SHORTLIST = 20
RERANK_PER_LANGUAGE = 10


class RagRetriever:
    def __init__(self, index):
        self.index = index

    def search(self, request: RetrievalRequest) -> RetrievalResponse:
        return self.trace(request).response

    def _verified_hits(self, hits, spec):
        for hit in hits:
            if not self.index.verifier.allows(hit.chunk, spec):
                raise ValueError("retrieval branch returned an ineligible policy")
            self.index.verifier.verify(hit.chunk.citation)
        return hits

    def _rerank(self, query, candidates, spec):
        spans = []
        for parent in candidates:
            chunks = self.index.parents[parent]
            if not all(self.index.verifier.allows(chunk, spec) for chunk in chunks):
                raise ValueError("rerank candidate is ineligible on the pinned source")
            spans.extend(chunks)
        # A short clause contributes its full raw text. Long clauses contribute
        # raw source windows and are collapsed by their highest logit.
        scores = self.index.reranker.score_pairs(query, [chunk.citation.quote for chunk in spans])
        if len(scores) != len(spans) or not all(math.isfinite(score) for score in scores):
            raise ValueError("invalid cross-encoder score batch")
        return top_parents(Hit(chunk, float(score)) for chunk, score in zip(spans, scores, strict=True))

    def trace(self, request: RetrievalRequest) -> RetrievalTrace:
        spec = EligibilitySpec.from_context(request.principal, request.as_of)
        if not self.index.has_eligible(spec):
            return self._response(request, (), AbstentionDiagnostic(reason="no_eligible_candidates"))

        mode = request.mode
        query = request.args.query
        branches = {}
        background_hits = None
        if mode != "dense":
            bm25 = self.index.naive if mode == "bm25_naive" else self.index.bm25
            branches["bm25"] = self._verified_hits(bm25.search(query, spec, LEXICAL_DEPTH), spec)
        if mode in ("dense", "hybrid", "hybrid_rerank"):
            dense = self.index.dense.search(query, spec)
            branches["dense"] = self._verified_hits(dense.ranked, spec)

        scores = reciprocal_ranks(branches) if len(branches) > 1 else {}
        ranked_parents = (sorted(scores, key=lambda key: fusion_key(key, scores)) if scores
                          else [hit.chunk.parent for hit in next(iter(branches.values()))])
        if mode == "hybrid_rerank":
            shortlist = ranked_parents[:HYBRID_SHORTLIST]
            extra = dense.vi[:RERANK_PER_LANGUAGE] + dense.en[:RERANK_PER_LANGUAGE]
            extra = self._verified_hits(extra, spec)
            candidates = dict.fromkeys(shortlist + [hit.chunk.parent for hit in extra])
            branches["ce"] = ce_hits = self._rerank(query, candidates, spec)
            shortlist_parents = set(shortlist)
            background_hits = [hit for hit in ce_hits if hit.chunk.parent in shortlist_parents]
            scores = reciprocal_ranks(branches)
            ce_scores = {hit.chunk.parent: hit.score for hit in ce_hits}

            def reranked_key(parent):
                logit = ce_scores[parent]
                return (0, -logit, *fusion_key(parent, scores)) if logit >= PROMOTION_LOGIT else (
                    1, 0.0, *fusion_key(parent, scores))

            ranked_parents = sorted(candidates, key=reranked_key)

        matches = defaultdict(dict)
        for branch, hits in branches.items():
            for rank, hit in enumerate(hits, 1):
                matches[hit.chunk.parent][branch] = (rank, hit)
        rows = []
        for rank, parent in enumerate(ranked_parents[:request.top_k], 1):
            branch_hits = matches[parent]
            best = branch_hits.get("ce") or min(branch_hits.values(), key=lambda item: item[0])
            chunk = best[1].chunk
            if not self.index.verifier.allows(chunk, spec):
                raise ValueError("output clause is ineligible on the pinned source")
            rows.append(RankedClause(
                rank=rank, citation=self.index.verifier.verify(chunk.citation),
                branch_ranks={branch: hit[0] for branch, hit in branch_hits.items()},
                branch_scores={branch: hit[1].score for branch, hit in branch_hits.items()},
                rrf_score=scores.get(parent),
                access_level=("supervisor" if "supervisor" in (chunk.doc_access_level, chunk.clause_access_level)
                              else "support" if "support" in (chunk.doc_access_level, chunk.clause_access_level)
                              else "public"),
            ))
        diagnostic = (evaluate_evidence(branches.get("ce", []), background_hits) if rows
                      else AbstentionDiagnostic(reason="low_confidence"))
        return self._response(request, tuple(rows), diagnostic)

    def _response(self, request, rows, diagnostic):
        reason = diagnostic.reason if not rows or request.apply_abstention_guard else None
        returned = [] if reason else list(rows)
        return RetrievalTrace(
            RetrievalResponse(generation=self.index.generation, mode=request.mode, ranked_clauses=returned,
                              citations=[row.citation for row in returned], abstained=reason is not None,
                              abstention_reason=reason),
            rows, diagnostic,
        )
