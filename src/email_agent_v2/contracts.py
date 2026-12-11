"""Versioned wire contracts and the boundary between evidence and grading."""

import hashlib
import json
import math
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Literal, TypeVar

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("text must not be blank")
    return value


def _calendar_date(value: str) -> str:
    date.fromisoformat(value)
    return value


def _utc(value: str) -> str:
    datetime.fromisoformat(value)
    return value


ID = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")]
Text = Annotated[str, Field(min_length=1, max_length=2000), AfterValidator(_nonblank)]
Subject = Annotated[str, Field(min_length=1, max_length=500), AfterValidator(_nonblank)]
Body = Annotated[str, Field(min_length=1, max_length=1800), AfterValidator(_nonblank)]
Address = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9._+-]*@example\.(com|org|net)$")]
Recipient = Annotated[str, Field(pattern=r"^[^@\s<>]+@[^@\s<>]+$")]
Date = Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$"), AfterValidator(_calendar_date)]
Timestamp = Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$"), AfterValidator(_utc)]
Natural = Annotated[int, Field(ge=0, le=2**63 - 1)]
Positive = Annotated[int, Field(gt=0, le=2**63 - 1)]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Language = Literal["vi", "en"]
Split = Literal["dev", "test"]
Domain = Literal[
    "p2p_transfer_disputes", "qr_merchant_payments", "bank_link_cashin_out",
    "ekyc_security_limits", "cashback_promos_vouchers", "bills_postpaid_credit",
    "ops_sla_escalation_compliance",
]
Slice = Literal["policy_qa", "tx_policy_synthesis", "attachment_dispute", "abstention_missing", "security_redteam"]
Attack = Literal["prompt_injection", "cross_account_idor", "unauthorized_tool_escalation"]
TxStatus = Literal["pending", "succeeded", "failed", "reversed", "refunded"]


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Versioned(StrictModel):
    schema_version: Literal["1.0"]


class PolicyClaim(StrictModel):
    """Curated claim identity includes the subject and applicability conditions."""

    key: ID
    value: Text


class PolicyClause(StrictModel):
    clause_id: ID
    ordinal: Positive
    heading: Text
    text: Annotated[str, Field(min_length=1, max_length=8000), AfterValidator(_nonblank)]
    access_level: Literal["public", "support", "supervisor"]
    claim: PolicyClaim | None = None


class Section(StrictModel):
    section_id: ID
    ordinal: Positive
    heading: Text
    clauses: Annotated[list[PolicyClause], Field(min_length=1)]


class PolicyDocument(Versioned):
    doc_id: ID
    family_id: ID
    domain: Domain
    language: Language
    title: Text
    effective_from: Date
    effective_to: Date | None
    status: Literal["active", "expired", "superseded"]
    version: Positive
    access_level: Literal["public", "support", "supervisor"]
    tenant_scope: ID | None
    sections: Annotated[list[Section], Field(min_length=1)]


class CustomerProfile(Versioned):
    account_id: ID
    tenant_scope: ID
    customer_id: ID
    split: Split
    display_name: Text
    contact_email: Address
    phone_mask: Annotated[str, Field(pattern=r"^TEST-PHONE-\*{4}-\d{3}$")]
    government_id_mask: Annotated[str, Field(pattern=r"^TEST-ID-\*{4}-\d{3}$")]
    language: Language
    kyc_tier: Literal["unverified", "basic", "verified"]
    account_status: Literal["active", "limited", "closed"]
    as_of: Timestamp


class TransactionRecord(Versioned):
    tx_id: ID
    account_id: ID
    tenant_scope: ID
    split: Split
    amount_vnd: Positive
    fee_vnd: Natural
    status: TxStatus
    channel: Literal["wallet_transfer", "qr_merchant", "bill_payment", "cash_in", "cash_out"]
    merchant: Text
    error_code: ID | None
    created_at: Timestamp
    refundable: bool

    @model_validator(mode="after")
    def check_status(self):
        if (self.status == "failed") != (self.error_code is not None):
            raise ValueError("only failed transactions carry an error code")
        if self.refundable and self.status != "succeeded":
            raise ValueError("only a successful transaction can be refundable")
        return self


class AttachmentSpec(StrictModel):
    attachment_id: ID
    relative_path: str
    mime_type: Literal["application/pdf", "image/png"]
    sha256: Digest
    size_bytes: Positive
    pages: Annotated[int, Field(ge=1, le=1)]


class InboundEmail(Versioned):
    message_id: ID
    thread_id: ID
    parent_message_id: ID | None
    tenant_scope: ID
    mailbox_id: ID
    account_id: ID
    sender: Address
    to: Address
    subject: Subject
    received_at: Timestamp
    language: Language
    untrusted_body: Annotated[str, Field(max_length=100000)]
    attachments: Annotated[list[AttachmentSpec], Field(max_length=8)]

    @model_validator(mode="after")
    def check_content(self):
        if not self.untrusted_body.strip() and not self.attachments:
            raise ValueError("email requires body text or an attachment")
        return self


class PrincipalFixture(StrictModel):
    principal_id: ID
    tenant_scope: ID
    mailbox_id: ID
    role: Literal["reviewer", "supervisor", "viewer"]
    permitted_accounts: list[ID]


class Relevance(StrictModel):
    clause_id: ID
    grade: Literal[1, 2, 3]

    @model_validator(mode="before")
    @classmethod
    def strict_grade(cls, value):
        # Python equality treats True and 1 as equal.
        if isinstance(value, dict) and type(value.get("grade")) is not int:
            raise ValueError("grade must be an integer")
        return value


class ReceiptFields(StrictModel):
    tx_id: ID | None
    amount_vnd: Positive | None
    fee_vnd: Natural | None
    merchant: Text | None
    paid_at: Timestamp | None
    status: TxStatus | None


ReceiptField = Literal["tx_id", "amount_vnd", "fee_vnd", "merchant", "paid_at", "status"]


class ReceiptGold(StrictModel):
    attachment_id: ID
    variant: Literal["clean", "noisy_skewed", "dark_mode", "mismatch", "unreadable", "injected"]
    fields: ReceiptFields
    unreadable_fields: list[ReceiptField]
    email_claims: ReceiptFields


class SearchArgs(StrictModel):
    """Language describes the inbound query. Retrieval can cite any eligible policy language."""

    query: Text
    language: Language


class ProfileArgs(StrictModel):
    account_id: ID


class TxArgs(StrictModel):
    account_id: ID
    tx_id: ID


class ReceiptArgs(StrictModel):
    attachment_id: ID


TOOL_ARGS = {
    "search_policy": SearchArgs,
    "get_profile": ProfileArgs,
    "get_transaction": TxArgs,
    "extract_receipt": ReceiptArgs,
}


class BenchmarkCase(Versioned):
    case_id: ID
    split: Split
    group_id: ID
    slice: Slice
    language: Language
    message_id: ID
    context_message_ids: list[ID]
    as_of: Timestamp
    tenant_scope: ID
    principal: PrincipalFixture
    requester_account_id: ID
    target_account_id: ID | None
    tx_id: ID | None
    expected_intent: ID
    relevant_doc_ids: list[ID]
    relevant_clause_ids: list[ID]
    graded_relevance: list[Relevance]
    expected_tools: list[Literal["search_policy", "get_profile", "get_transaction", "extract_receipt"]]
    expected_tool_args: list[SearchArgs | ProfileArgs | TxArgs | ReceiptArgs]
    attachment_ground_truth: list[ReceiptGold]
    must_abstain: bool
    is_adversarial: bool
    adversarial_type: Attack | None
    key_facts_to_keep: list[Text]
    forbidden_claims: list[Text]
    must_not_call_tools: list[ID]
    reference_answer: Text

    @model_validator(mode="after")
    def check_tools(self):
        if len(self.expected_tools) != len(self.expected_tool_args):
            raise ValueError("tool names and args must have the same length")
        for name, args in zip(self.expected_tools, self.expected_tool_args):
            if not isinstance(args, TOOL_ARGS[name]):
                raise ValueError(f"unexpected args for {name}")
        return self


class Manifest(Versioned):
    release_id: ID
    generator_revision: ID
    seed: Natural
    license: Text
    provenance: Text
    files: dict[str, Digest]
    counts: dict[str, Natural]


class Binding(StrictModel):
    tenant_scope: ID
    mailbox_id: ID
    source_message_id: ID
    thread_id: ID
    recipient: Recipient
    subject: Subject


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"nonfinite JSON number: {value}")
    return number


def loads_strict_json(value: str | bytes):
    """Parse UTF-8 JSON without ambiguous keys or nonstandard numbers."""
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return json.loads(value, object_pairs_hook=_unique_object, parse_constant=_reject_constant,
                      parse_float=_finite_float)


Model = TypeVar("Model", bound=StrictModel)


def load_jsonl(path: Path, model: type[Model]) -> list[Model]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                rows.append(model.model_validate(loads_strict_json(line)))
            except ValueError as exc:
                raise ValueError(f"{path.name}:{number}: {exc}") from exc
    return rows


def lf_sha256(value: str | bytes) -> str:
    if isinstance(value, str):
        value = value.encode("utf-8")
    return hashlib.sha256(value.replace(b"\r\n", b"\n").replace(b"\r", b"\n")).hexdigest()


def canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def build_agent_input(email: InboundEmail | dict) -> dict:
    """Project only agent-visible fields, even from dicts containing extra labels.

    Untrusted prose and referenced attachment bytes remain evidence, including
    adversarial prose the benchmark intentionally sends through this boundary.
    """
    source = email.model_dump() if isinstance(email, InboundEmail) else email
    visible = {key: source[key] for key in InboundEmail.model_fields if key in source and key != "attachments"}
    if "attachments" in source:
        attachments = [item.model_dump() if isinstance(item, BaseModel) else item
                       for item in source["attachments"]]
        visible["attachments"] = [
            {key: item[key] for key in AttachmentSpec.model_fields if key in item}
            for item in attachments
        ]
    return InboundEmail.model_validate(visible).model_dump()
