"""One policy scope for lexical statistics, Qdrant filters and citation checks."""

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from pydantic import TypeAdapter

from ..contracts import Date, PolicyClause, PolicyDocument, PrincipalFixture, Timestamp
from .chunking import OPEN_END
from .models import PolicyChunk

_LOCAL_TIME = timezone(timedelta(hours=7), "Asia/Ho_Chi_Minh")
_ACCESS = {
    "viewer": ("public",),
    "reviewer": ("public", "support"),
    "supervisor": ("public", "support", "supervisor"),
}
_AS_OF = TypeAdapter(Date | Timestamp)


def tenant_tag(tenant_scope: str | None) -> str:
    return "global" if tenant_scope is None else f"tenant/{tenant_scope}"


def payload(chunk: PolicyChunk) -> dict:
    return {
        "status": chunk.status,
        "effective_from_ord": chunk.effective_from_ord,
        "effective_to_ord": chunk.effective_to_ord,
        "doc_access_level": chunk.doc_access_level,
        "clause_access_level": chunk.clause_access_level,
        "tenant_tag": tenant_tag(chunk.tenant_scope),
        "language": chunk.citation.language,
    }


@dataclass(frozen=True, slots=True)
class EligibilitySpec:
    day: int
    access: tuple[str, ...]
    tenant_scope: str

    @classmethod
    def from_context(cls, principal: PrincipalFixture, as_of: str):
        as_of = _AS_OF.validate_python(as_of)
        local_date = (date.fromisoformat(as_of) if len(as_of) == 10
                      else datetime.fromisoformat(as_of).astimezone(_LOCAL_TIME).date())
        return cls(local_date.toordinal(), _ACCESS[principal.role], principal.tenant_scope)

    def _allows(self, status, start, end, doc_access, clause_access, tenant_scope) -> bool:
        return (status == "active" and start <= self.day < end
                and doc_access in self.access and clause_access in self.access
                and (tenant_scope is None or tenant_scope == self.tenant_scope))

    def allows(self, chunk: PolicyChunk) -> bool:
        return self._allows(chunk.status, chunk.effective_from_ord, chunk.effective_to_ord,
                            chunk.doc_access_level, chunk.clause_access_level, chunk.tenant_scope)

    def allows_source(self, doc: PolicyDocument, clause: PolicyClause) -> bool:
        return self._allows(
            doc.status, date.fromisoformat(doc.effective_from).toordinal(),
            date.fromisoformat(doc.effective_to).toordinal() if doc.effective_to else OPEN_END,
            doc.access_level, clause.access_level, doc.tenant_scope,
        )

    def qdrant_filter(self, pool_language=None):
        from qdrant_client import models

        conditions = [
            models.FieldCondition(key="status", match=models.MatchValue(value="active")),
            models.FieldCondition(key="effective_from_ord", range=models.Range(lte=self.day)),
            models.FieldCondition(key="effective_to_ord", range=models.Range(gt=self.day)),
            models.FieldCondition(key="doc_access_level", match=models.MatchAny(any=list(self.access))),
            models.FieldCondition(key="clause_access_level", match=models.MatchAny(any=list(self.access))),
            models.FieldCondition(key="tenant_tag",
                                  match=models.MatchAny(any=["global", tenant_tag(self.tenant_scope)])),
        ]
        if pool_language is not None:
            conditions.append(models.FieldCondition(key="language", match=models.MatchValue(value=pool_language)))
        return models.Filter(must=conditions)
