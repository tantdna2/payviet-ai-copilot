"""Offline model adapters and deterministic test doubles."""

import math
from array import array
from functools import lru_cache
from hashlib import sha256
from typing import Protocol, Sequence

from .lexical import tokenize

E5_MODEL = "intfloat/multilingual-e5-small"
E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
CE_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
CE_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
QUERY_TOKENS = 128


class Embedder(Protocol):
    identity: str
    dimension: int

    def encode_queries(self, texts: list[str]) -> Sequence[Sequence[float]]: ...
    def encode_passages(self, texts: list[str]) -> Sequence[Sequence[float]]: ...


class Reranker(Protocol):
    identity: str

    def score_pairs(self, query: str, passages: list[str]) -> Sequence[float]: ...


def validate_vectors(vectors, count, dimension):
    if len(vectors) != count:
        raise ValueError("embedding batch is misaligned")
    for vector in vectors:
        if (len(vector) != dimension or not all(math.isfinite(value) for value in vector)
                or not math.isclose(math.fsum(float(value) ** 2 for value in vector), 1, abs_tol=1e-4)):
            raise ValueError("embedding must have the expected dimension and unit norm")
    return vectors


class HashEmbedder:
    identity = "sha256-token-hashing/v1"
    dimension = 128

    def encode_queries(self, texts):
        rows = []
        for text in texts:
            vector = [0.0] * self.dimension
            for token in tokenize(text) or ["empty"]:
                digest = sha256(token.encode("utf-8")).digest()
                vector[int.from_bytes(digest[:4], "big") % self.dimension] += 1
            norm = math.hypot(*vector)
            rows.append(array("f", (value / norm for value in vector)))
        return rows

    def encode_passages(self, texts):
        return self.encode_queries(texts)


class LexicalOverlapReranker:
    identity = "token-overlap/v1"

    def score_pairs(self, query, passages):
        terms = set(tokenize(query))
        return [12.0 * len(terms.intersection(tokenize(passage))) / max(len(terms), 1) - 6.0
                for passage in passages]


class _TokenBudget:
    def token_count(self, text):
        return len(self.tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"])

    def cap_query(self, text):
        offsets = self.tokenizer(text, add_special_tokens=False, verbose=False,
                                 return_offsets_mapping=True)["offset_mapping"]
        return text if len(offsets) <= QUERY_TOKENS else text[:offsets[QUERY_TOKENS - 1][1]]


class E5Embedder(_TokenBudget):
    identity = f"{E5_MODEL}@{E5_REVISION}"

    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(E5_MODEL, revision=E5_REVISION, device="cpu", local_files_only=True)
        self.tokenizer = self.model.tokenizer
        self.max_length = self.model.max_seq_length
        self.dimension = self.model.get_embedding_dimension()

    def passage_tokens(self, text):
        return len(self.tokenizer("passage: " + text, verbose=False)["input_ids"])

    def _encode(self, texts):
        return self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                 show_progress_bar=False).astype("float32", copy=False)

    def encode_queries(self, texts):
        return self._encode(["query: " + self.cap_query(text) for text in texts])

    def encode_passages(self, texts):
        return self._encode(["passage: " + text for text in texts])


class LocalCrossEncoder(_TokenBudget):
    identity = f"{CE_MODEL}@{CE_REVISION}:raw-logit"

    def __init__(self):
        from sentence_transformers import CrossEncoder
        from torch.nn import Identity

        self.model = CrossEncoder(CE_MODEL, revision=CE_REVISION, device="cpu",
                                  local_files_only=True, activation_fn=Identity())
        self.tokenizer = self.model.tokenizer
        self.body_budget = (self.model.max_seq_length - QUERY_TOKENS
                            - self.tokenizer.num_special_tokens_to_add(pair=True))

    def score_pairs(self, query, passages):
        query = self.cap_query(query)
        pairs = [(query, text) for text in passages]
        return self.model.predict(pairs, batch_size=16, show_progress_bar=False).tolist()


@lru_cache(maxsize=1)
def _local_backends():
    import torch

    # Small CPU batches run with fewer intra-op threads on the target host.
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    return E5Embedder(), LocalCrossEncoder()


def make_backends(backend):
    if backend == "fixture":
        return HashEmbedder(), LexicalOverlapReranker()
    if backend == "local":
        try:
            return _local_backends()
        except (ImportError, OSError) as exc:
            raise ValueError(f"local RAG needs the rag extras and cached pinned model snapshots: {exc}") from exc
    raise ValueError(f"unknown RAG backend: {backend}")
