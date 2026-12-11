"""Resolve evidence against a pinned, privately owned policy snapshot."""

from copy import deepcopy
from hashlib import sha256
from io import StringIO
from pathlib import Path

from ..contracts import Manifest, PolicyDocument, lf_sha256, loads_strict_json
from .models import CitationSpan, PolicyChunk


class CitationVerifier:
    def __init__(self, documents: list[PolicyDocument], corpus_sha256: str):
        self.corpus_sha256 = corpus_sha256
        self._sources = {}
        seen_docs, seen_clauses, seen_sections = set(), set(), set()
        for doc in deepcopy(documents):
            if (doc.doc_id, doc.version) in seen_docs:
                raise ValueError(f"ambiguous policy revision: {doc.doc_id} v{doc.version}")
            seen_docs.add((doc.doc_id, doc.version))
            for section in doc.sections:
                section_key = (doc.doc_id, doc.version, section.section_id)
                if section_key in seen_sections:
                    raise ValueError(f"ambiguous policy section: {section.section_id}")
                seen_sections.add(section_key)
                for clause in section.clauses:
                    key = (doc.doc_id, doc.version, clause.clause_id)
                    if key in seen_clauses:
                        raise ValueError(f"ambiguous policy clause: {clause.clause_id}")
                    seen_clauses.add(key)
                    self._sources[key] = (doc, section.section_id, clause)

    def verify(self, citation: CitationSpan) -> CitationSpan:
        if citation.corpus_sha256 != self.corpus_sha256:
            raise ValueError("citation does not resolve against the pinned corpus")
        return self.verify_source(citation)

    def verify_source(self, citation: CitationSpan, *, eligibility=None) -> CitationSpan:
        """Verify an exact revision and quote across corpus generations."""
        source = self._sources.get(citation.parent)
        if source is None:
            raise ValueError("citation does not resolve against the pinned corpus")
        doc, section_id, clause = source
        if eligibility is not None and not eligibility.allows_source(doc, clause):
            raise ValueError("citation source is not eligible")
        start, end = citation.start_char, citation.end_char
        if (citation.section_id != section_id or citation.language != doc.language
                or not 0 <= start < end <= len(clause.text)):
            raise ValueError("citation metadata or offsets do not match the pinned source")
        quote = clause.text[start:end]
        if quote != citation.quote or sha256(quote.encode("utf-8")).hexdigest() != citation.quote_sha256:
            raise ValueError("citation quote or digest does not match the pinned source")
        return citation

    def allows(self, chunk: PolicyChunk, spec) -> bool:
        source = self._sources.get(chunk.parent)
        return source is not None and spec.allows_source(source[0], source[2])


def read_policies(path: Path) -> tuple[bytes, list[PolicyDocument]]:
    manifest, _ = read_manifest(path.parent)
    raw = path.read_bytes()
    if manifest is not None and manifest.files.get(path.name) != lf_sha256(raw):
        raise ValueError("policy corpus digest differs from the data manifest")
    return raw, parse_policies(raw)


def read_manifest(data_dir: Path) -> tuple[Manifest | None, str | None]:
    path = data_dir / "manifest.json"
    if not path.exists():
        return None, None
    raw = path.read_bytes()
    return Manifest.model_validate(loads_strict_json(raw)), lf_sha256(raw)


def parse_policies(raw: bytes) -> list[PolicyDocument]:
    documents = []
    for line_no, line in enumerate(StringIO(raw.decode("utf-8")), 1):
        try:
            documents.append(PolicyDocument.model_validate(loads_strict_json(line)))
        except ValueError as exc:
            raise ValueError(f"policies.jsonl:{line_no}: {exc}") from exc
    if not documents:
        raise ValueError("policy corpus is empty")
    return documents
