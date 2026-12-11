"""Exact cosine retrieval with eligibility filters and balanced language pools."""

import math
from dataclasses import dataclass
from pathlib import Path

from .backends import validate_vectors
from .eligibility import payload
from .ranking import Hit, hit_key, top_parents, top_parents_in_order

COLLECTION = "policy_chunks"
DENSE_DEPTH = 30
OVERALL_DEPTH = 20
PER_LANGUAGE_DEPTH = 15


@dataclass(frozen=True, slots=True)
class DenseResults:
    ranked: list[Hit]
    vi: list[Hit]
    en: list[Hit]


class DenseIndex:
    def __init__(self, chunks, embedder, *, backend, path: Path | None = None, build=True):
        self.chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self.embedder = embedder
        self.client = None
        if backend == "fixture":
            self.vectors = validate_vectors(embedder.encode_passages([c.retrieval_text for c in chunks]),
                                            len(chunks), embedder.dimension)
            return
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as exc:
            raise ValueError("local dense retrieval requires qdrant-client") from exc
        if not build and (path is None or not path.is_dir()):
            raise ValueError("index generation is missing its Qdrant store")
        self.client = QdrantClient(path=str(path)) if path is not None else QdrantClient(":memory:")
        try:
            if build:
                self.client.create_collection(
                    COLLECTION, vectors_config=models.VectorParams(size=embedder.dimension,
                                                                   distance=models.Distance.COSINE),
                )
                vectors = validate_vectors(embedder.encode_passages([c.retrieval_text for c in chunks]),
                                           len(chunks), embedder.dimension)
                if chunks:
                    self.client.upsert(COLLECTION, points=[
                        models.PointStruct(id=c.chunk_id, vector=list(map(float, v)), payload=payload(c))
                        for c, v in zip(chunks, vectors, strict=True)
                    ])
            self._verify_store(models)
        except Exception:
            self.close()
            raise

    def _verify_store(self, models):
        config = self.client.get_collection(COLLECTION).config.params.vectors
        if (not isinstance(config, models.VectorParams)
                or config.size != self.embedder.dimension or config.distance != models.Distance.COSINE):
            raise ValueError("incompatible Qdrant vector configuration")
        offset = None
        seen = set()
        while True:
            points, offset = self.client.scroll(COLLECTION, limit=512, offset=offset,
                                                with_payload=True, with_vectors=True)
            validate_vectors([point.vector for point in points], len(points), self.embedder.dimension)
            for point in points:
                chunk = self.chunks.get(point.id)
                if chunk is None or point.payload != payload(chunk):
                    raise ValueError("Qdrant payload differs from the pinned policy corpus")
                seen.add(point.id)
            if offset is None:
                break
        if seen != self.chunks.keys():
            raise ValueError("Qdrant points do not match the pinned policy corpus")

    def close(self):
        if self.client is not None:
            self.client.close()

    def _pool(self, query, spec, limit, language=None):
        if self.client is None:
            return top_parents(
                (Hit(chunk, math.fsum(a * b for a, b in zip(query, vector, strict=True)))
                 for chunk, vector in zip(self.chunks.values(), self.vectors, strict=True)
                 if spec.allows(chunk) and (language is None or chunk.citation.language == language)),
                limit,
            )
        depth = limit
        while True:
            # Embedded Qdrant uses exact brute-force cosine search.
            rows = self.client.query_points(
                COLLECTION, query=list(map(float, query)), query_filter=spec.qdrant_filter(language),
                limit=depth, with_payload=False,
            ).points
            ranked = top_parents(Hit(self.chunks[row.id], row.score) for row in rows)
            if len(ranked) >= limit or len(rows) < depth or depth >= len(self.chunks):
                return ranked[:limit]
            depth *= 2

    def search(self, query, spec) -> DenseResults:
        vector = validate_vectors(self.embedder.encode_queries([query]), 1, self.embedder.dimension)[0]
        overall = self._pool(vector, spec, OVERALL_DEPTH)
        vi = self._pool(vector, spec, PER_LANGUAGE_DEPTH, "vi")
        en = self._pool(vector, spec, PER_LANGUAGE_DEPTH, "en")
        # Reserve room below the global top 20 for strong candidates from the
        # language underrepresented there, keeping a shared cosine score.
        vi_count = sum(hit.chunk.citation.language == "vi" for hit in overall)
        pools = (vi, en) if vi_count <= len(overall) - vi_count else (en, vi)
        alternates = [hit for pair in zip(*pools) for hit in pair]
        tails = sorted(vi + en, key=hit_key)
        ranked = list(top_parents_in_order(overall + alternates + tails))[:DENSE_DEPTH]
        return DenseResults(ranked, vi, en)
