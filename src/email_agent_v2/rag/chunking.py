"""Contextual retrieval passages with half-open offsets into original Unicode."""

import re
from bisect import bisect_right
from datetime import date
from hashlib import sha256
from uuid import NAMESPACE_URL, uuid5

from ..contracts import PolicyDocument
from .models import CitationSpan, PolicyChunk

MAX_BODY_TOKENS = 320
OVERLAP_WORDS = 32
OPEN_END = date.max.toordinal() + 1


class ClauseChunker:
    def __init__(self, embedder=None, reranker=None):
        self.embedder = embedder
        self.reranker = reranker
        self.max_model_tokens = {"passage": 0, "reranker_body": 0}

    def _header(self, headings):
        distinct = []
        for heading in headings:
            heading = " ".join(heading.split())
            if heading and (not distinct or heading.casefold() != distinct[-1].casefold()):
                distinct.append(heading)
        shortened = [heading[:96] for heading in distinct]
        if not shortened:
            return (), ""
        header = "[" + " | ".join(shortened) + "]\n"
        while self.embedder and self.embedder.token_count(header) > 88:
            longest = max(range(len(shortened)), key=lambda index: len(shortened[index]))
            if not shortened[longest]:
                return tuple(distinct), ""
            shortened[longest] = shortened[longest][:-1]
            header = "[" + " | ".join(shortened) + "]\n"
        return tuple(distinct), header

    def _budget(self, span, header):
        passage = self.embedder.passage_tokens(header + span) if self.embedder else 0
        body = self.reranker.token_count(span) if self.reranker else 0
        fits = (
            (not self.embedder or (self.embedder.token_count(span) <= MAX_BODY_TOKENS
                                  and passage <= self.embedder.max_length))
            and (not self.reranker or body <= min(MAX_BODY_TOKENS, self.reranker.body_budget))
        )
        return fits, passage, body

    def _spans(self, text, header):
        words = list(re.finditer(r"\S+", text))
        word_ends = [word.end() for word in words]
        start = previous_end = 0
        while word_ends and start < word_ends[-1]:
            start_word = bisect_right(word_ends, start)
            low, high = start_word + 1, min(start_word + MAX_BODY_TOKENS, len(words))
            limit = start_word
            end = len(text)
            while low <= high:
                mid = (low + high) // 2
                candidate = len(text) if mid == len(words) else words[mid].start()
                if self._budget(text[start:candidate], header)[0]:
                    limit, end = mid, candidate
                    low = mid + 1
                else:
                    high = mid - 1
            if limit == start_word:
                # One whitespace word can contain more than a model window of subwords.
                low = start + 1
                high = word_ends[start_word]
                end = start
                while low <= high:
                    mid = (low + high) // 2
                    if self._budget(text[start:mid], header)[0]:
                        end = mid
                        low = mid + 1
                    else:
                        high = mid - 1
                if end == start:
                    raise ValueError("cannot fit a policy character inside the token budget")
                if end <= words[start_word].start():
                    start = words[start_word].start()
                    continue
            if end <= previous_end:
                start = previous_end
                continue
            _, passage, body = self._budget(text[start:end], header)
            self.max_model_tokens["passage"] = max(self.max_model_tokens["passage"], passage)
            self.max_model_tokens["reranker_body"] = max(self.max_model_tokens["reranker_body"], body)
            yield start, end
            if end >= len(text):
                break
            previous_end = end
            if limit > start_word:
                next_word = max(start_word + 1, limit - OVERLAP_WORDS)
                start = words[next_word].start()
            else:
                start = end

    def chunks(self, documents: list[PolicyDocument], corpus_sha256: str) -> list[PolicyChunk]:
        result = []
        for doc in documents:
            from_ord = date.fromisoformat(doc.effective_from).toordinal()
            to_ord = date.fromisoformat(doc.effective_to).toordinal() if doc.effective_to else OPEN_END
            if from_ord >= to_ord:
                raise ValueError(f"policy validity interval is empty: {doc.doc_id}")
            for section in sorted(doc.sections, key=lambda row: row.ordinal):
                for clause in sorted(section.clauses, key=lambda row: row.ordinal):
                    headings, header = self._header((doc.title, section.heading, clause.heading))
                    for start, end in self._spans(clause.text, header):
                        quote = clause.text[start:end]
                        citation = CitationSpan(
                            corpus_sha256=corpus_sha256, doc_id=doc.doc_id, version=doc.version,
                            section_id=section.section_id, clause_id=clause.clause_id,
                            language=doc.language, start_char=start, end_char=end, quote=quote,
                            quote_sha256=sha256(quote.encode("utf-8")).hexdigest(),
                        )
                        key = f"{corpus_sha256}/{doc.doc_id}/{doc.version}/{clause.clause_id}/{start}/{end}"
                        result.append(PolicyChunk(
                            str(uuid5(NAMESPACE_URL, key)), citation, doc.family_id, doc.domain,
                            clause.ordinal, headings, clause.text, header + quote, doc.access_level,
                            clause.access_level, doc.tenant_scope, doc.status, from_ord, to_ord,
                            (clause.claim.key, clause.claim.value) if clause.claim else None,
                        ))
        return result
