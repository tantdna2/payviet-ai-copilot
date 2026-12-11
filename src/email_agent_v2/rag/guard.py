"""Evidence decisions using raw cross-encoder confidence and explicit claims."""

import statistics
import unicodedata

from .models import AbstentionDiagnostic

PROMOTION_LOGIT = 1.0
LOW_CONFIDENCE_LOGIT = -3.5
LOW_CONFIDENCE_Z = 2.0
MAD_SCALE = 1.4826
MIN_SCALE = 0.25


def _conflicting_claims(hits):
    seen = {}
    for hit in hits:
        claim = hit.chunk.claim
        if claim is None or hit.score < PROMOTION_LOGIT:
            continue
        key = hit.chunk.domain, claim[0]
        value = " ".join(unicodedata.normalize("NFC", claim[1]).casefold().split())
        if seen.setdefault(key, value) != value:
            return True
    return False


def evaluate_evidence(ce_hits, background_hits=None) -> AbstentionDiagnostic:
    if not ce_hits:
        return AbstentionDiagnostic()
    top = max(hit.score for hit in ce_hits)
    ref = background_hits or ce_hits
    logits = [hit.score for hit in ref]
    median = statistics.median(logits)
    mad = statistics.median(abs(score - median) for score in logits)
    scale = max(MAD_SCALE * mad, statistics.pstdev(logits), MIN_SCALE)
    z_score = (top - median) / scale
    reason = None
    if _conflicting_claims(ce_hits):
        reason = "conflicting_evidence"
    elif top < LOW_CONFIDENCE_LOGIT and z_score < LOW_CONFIDENCE_Z:
        reason = "low_confidence"
    return AbstentionDiagnostic(ce_top1=top, ce_z=z_score, reason=reason, ce_candidates=len(ce_hits))
