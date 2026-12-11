"""Stable ordering and span-to-clause aggregation for retrieval branches."""

from collections import defaultdict
from dataclasses import dataclass

from .models import PolicyChunk

RRF_K = 60


@dataclass(frozen=True, slots=True)
class Hit:
    chunk: PolicyChunk
    score: float


def hit_key(hit: Hit):
    citation = hit.chunk.citation
    return -hit.score, citation.clause_id, citation.doc_id, citation.version, citation.start_char


def top_parents(hits, limit=None) -> list[Hit]:
    by_parent = {}
    for hit in sorted(hits, key=hit_key):
        by_parent.setdefault(hit.chunk.parent, hit)
    return list(by_parent.values())[:limit]


def reciprocal_ranks(branches):
    scores = defaultdict(float)
    for hits in branches.values():
        for rank, hit in enumerate(top_parents_in_order(hits), 1):
            scores[hit.chunk.parent] += 1 / (RRF_K + rank)
    return dict(scores)


def top_parents_in_order(hits):
    seen = set()
    for hit in hits:
        key = hit.chunk.parent
        if key not in seen:
            seen.add(key)
            yield hit


def fusion_key(parent, scores):
    doc_id, version, clause_id = parent
    return -scores[parent], clause_id, doc_id, version
