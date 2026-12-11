"""Build and pin one verified retrieval generation at a time."""

from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

from ..contracts import canonical_json, lf_sha256, loads_strict_json
from .backends import QUERY_TOKENS, make_backends
from .chunking import MAX_BODY_TOKENS, OVERLAP_WORDS, ClauseChunker
from .citations import CitationVerifier, parse_policies, read_policies
from .dense import DenseIndex
from .lexical import Bm25Index


class RagIndex:
    def __init__(self, raw, documents, backend, *, qdrant_path=None, pinned_manifest=None):
        self.backend = backend
        self.documents = documents
        digest = lf_sha256(raw)
        self.verifier = CitationVerifier(documents, digest)
        embedder, self.reranker = make_backends(backend)
        chunker = (ClauseChunker(embedder, self.reranker) if backend == "local" else ClauseChunker())
        self.chunks = chunker.chunks(documents, digest)
        self.parents = defaultdict(list)
        for chunk in self.chunks:
            self.parents[chunk.parent].append(chunk)
            self.verifier.verify(chunk.citation)
        self.metadata = {
            "index_format": 1, "corpus_sha256": digest, "backend": backend,
            "embedding": embedder.identity, "reranker": self.reranker.identity,
            "vector_dimension": embedder.dimension, "distance": "cosine",
            "documents": len(documents), "clauses": len(self.parents), "points": len(self.chunks),
            "max_body_tokens": MAX_BODY_TOKENS, "overlap_words": OVERLAP_WORDS,
            "query_tokens": QUERY_TOKENS, "max_observed_model_tokens": chunker.max_model_tokens,
        }
        self.generation = sha256(canonical_json(self.metadata).encode("utf-8")).hexdigest()
        self.metadata["generation"] = self.generation
        if pinned_manifest is not None and self.metadata != pinned_manifest:
            raise ValueError("index generation is incompatible with the policy snapshot or selected backend")
        fixture = backend == "fixture"
        self.bm25 = Bm25Index(self.chunks, fixture=fixture)
        self.naive = Bm25Index(self.chunks, naive=True, fixture=fixture)
        self.dense = DenseIndex(self.chunks, embedder, backend=backend, path=qdrant_path,
                                build=pinned_manifest is None)
        self.has_eligible = lru_cache(maxsize=64)(
            lambda spec: any(spec.allows(chunk) for chunk in self.chunks)
        )

    @classmethod
    def from_policies(cls, path: Path, backend="local"):
        return cls(*read_policies(path), backend)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.dense.close()


def build_index(data_dir: Path, index_dir: Path, backend="local") -> dict:
    raw, documents = read_policies(data_dir / "policies.jsonl")
    index_dir.mkdir(parents=True, exist_ok=True)
    name = uuid4().hex
    with TemporaryDirectory(prefix=".building-", dir=index_dir) as directory:
        staging = Path(directory) / "generation"
        staging.mkdir()
        with RagIndex(raw, documents, backend, qdrant_path=staging / "qdrant") as index:
            metadata = index.metadata
            (staging / "policies.jsonl").write_bytes(raw)
            (staging / "manifest.json").write_text(canonical_json(metadata) + "\n", encoding="utf-8", newline="\n")
        staging.rename(index_dir / name)
        pointer = Path(directory) / "CURRENT"
        pointer.write_text(name + "\n", encoding="ascii", newline="\n")
        pointer.replace(index_dir / "CURRENT")
    return metadata


def open_index(index_dir: Path, backend="local") -> RagIndex:
    name = (index_dir / "CURRENT").read_text(encoding="ascii").strip()
    if UUID(name).hex != name:
        raise ValueError("invalid index generation pointer")
    generation = index_dir / name
    metadata = loads_strict_json((generation / "manifest.json").read_bytes())
    if not isinstance(metadata, dict) or metadata.get("backend") != backend:
        raise ValueError("selected backend does not match the index generation")
    raw = (generation / "policies.jsonl").read_bytes()
    if lf_sha256(raw) != metadata.get("corpus_sha256"):
        raise ValueError("policy snapshot digest differs from the index manifest")
    return RagIndex(raw, parse_policies(raw), backend, qdrant_path=generation / "qdrant",
                    pinned_manifest=metadata)
