# PayViet V2 — Architecture, Trust Boundaries & Honesty Ledger (Sanitized Summary)

> **Revision Reference:** `1f0b86777ae297b658f65d68c077bff8b42bcc75` (**M10 Unaccepted Prototype**)  
> **Scope:** PayViet V2 only (excludes legacy V1 Gmail/Telegram digest components).

---

## 1. Layered System Architecture

PayViet V2 (`src/email_agent_v2/`) is organized into cleanly separated domain packages:

| Package | Responsibility |
| --- | --- |
| `contracts.py`, `validation.py` | Strict Pydantic v2 (`extra="forbid"`, `strict=True`) data models separating untrusted email/receipt text from verified ledger and policy records. |
| `rag/`, `kb/` | Versioned Knowledge Base repository and Hybrid RAG retriever (`BM25 + intfloat/multilingual-e5-small + cross-encoder/mmarco-mMiniLMv2`) with temporal validity (`as_of`), RBAC filtering (`PV-POL-038` isolation), and `[start_char, end_char)` citation verification. |
| `ocr/` | PDF/PNG receipt parser (`PyMuPDF` + `RapidOCR` CPU default), structured field extraction, indirect prompt-injection quarantine (`quarantine.py`), and 3-way email/receipt/ledger reconciliation (`reconcile.py`). |
| `agent/` | Read-only server-pinned tool registry (`tools.py`), LangGraph + deterministic fallback graph (`graph.py`), 11-rule post-generation `DraftVerifier` (`verifier.py`), and the M10 modular investigation pipeline (`investigation_contracts.py`, `investigation_state.py`, `investigation_ledger.py`, `investigation_verifier.py`, `investigation.py`). |
| `store/` | SQLite ACID store (`BEGIN IMMEDIATE`, `synchronous=FULL`, `foreign_keys=ON`), version-scoped draft/approval/outbox state machine, atomic schema migrations (`schema_v3.py`, `schema_m10.py`), and verified backup/restore (`backup.py`). |
| `api/` | Fail-closed FastAPI service (`app.py`, `auth.py`, `service.py`, `investigation_cases.py`, `investigation_routes.py`, `kb_routes.py`, `ticket_routes.py`), redacted allowlist JSON logging (`logging_trace.py`), and zero-CDN offline web consoles (`static/`). |
| `serving/`, `training/`, `data_engineering/` | Offline KV-cache batched serving & `merge_and_unload` benchmarking, FP16 LoRA / 4-bit QLoRA training pipelines, and audited 5-tier data engineering + leakage verification. |
| `eval/`, `eval_m9/`, `eval_m10/` | Pre-registered paired evaluation harnesses with bootstrap CIs, manifest SHA-256 verification, and sealed-test guards. |

---

## 2. Trust Boundaries

1. **Untrusted Input Boundary:** All customer messages (`subject`, `untrusted_body`) and receipt attachments are normalized (`NFKC`, zero-width stripping) and stripped of any grading metadata before entering triage or investigation analysis. Indirect prompt-injection strings in emails or receipts are quarantined before response drafting.
2. **Authentication & Scope Boundary:**
   - Fail-closed startup: requires `EMAIL_AGENT_V2_AUTH_JSON`, `--auth-config`, or loopback-only `--demo-auth`.
   - Rejects (`401`) missing, duplicate, or mixed auth headers (`Authorization: Bearer` vs. `X-API-Key`).
   - Constant-time `hmac.compare_digest` over 32-byte SHA-256 digests across the full principal list.
   - Customer portal identities (`/customer`) use a separate fixture token store from staff/supervisor desk identities (`/investigations`), with strict server-side `(tenant_scope, mailbox_id, permitted_accounts)` pinning.
3. **Browser CSP & XSS Boundary:**
   - Offline-only UI with strict CSP: `default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; base-uri 'none'; object-src 'none'; frame-ancestors 'none'; form-action 'none'`.
   - `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store` on `/v2/*`.
   - No `innerHTML`/`outerHTML`/`eval`; tokens stay in page memory only (never stored in cookies or browser storage).
4. **Held-Out Test Seal:** `EMAIL_AGENT_V2_KEEP_TEST_SEALED=1` rejects (`403`) any reference to `test`, `CASE-TEST-*`, `MSG-TEST-*`, or `ATT-TEST-*`. `Dockerfile.v2` also verifies at build time that no test-split files exist in the container image.
5. **Observability & Redaction:** Allowlisted structured JSON logs strip bearer tokens, API keys, capability tokens, untrusted bodies, and customer email strings from logs, traces, audit records, and HTTP errors.

---

## 3. Approval & Publication State Machine (`0 -> 1 -> 1`)

```mermaid
stateDiagram-v2
    [*] --> awaiting_review : create_draft (v1, gen1)
    awaiting_review --> revising : revise (valid edit_token)
    revising --> awaiting_review : DraftVerifier PASS (v+1, gen+1)
    revising --> awaiting_review : Guard/Verifier FAIL (same v, rotated tokens)
    awaiting_review --> approved : supervisor approve (verifier_passed & content hash bound, outbox = 0)
    approved --> send_uncertain : publish/send Phase 1 (durable fence committed)
    send_uncertain --> sent : delivery ACK (outbox = 1; replay returns same receipt -> 1)
    send_uncertain --> send_uncertain : timeout / SMTP error (no auto-retry; manual reconciliation)
    send_uncertain --> sent : reconcile-send resolution=sent
    send_uncertain --> blocked : reconcile-send resolution=blocked
```

**M10 Provenance Contract (`m10_provenance_v1`):**
- New investigation snapshots persist `status = "recorded"`, separating `current_sources` / `current_message_sources_by_field` (turns still supporting each active field such as `transaction_id`, `amount_vnd`, `transaction_time`, `merchant`) from `historical_turns` (superseded, partially superseded, or withdrawn turns with explicit `message_id` and `reason`).
- Legacy SQLite records created before M10 provenance persist `status = "legacy_unavailable"` and `historical_turns = null` without fabricating missing history.
- **Known Prototype Defect (`1f0b867`):** When a user replaces a prior transaction ID using an anaphoric reference across turns, the state resolver fails to resolve the antecedent (`6/6` channel/mode cases), enters `ambiguous`, skips ledger lookup, and attributes both old and new turns to `transaction_id`.

---

## 4. Three-Tier Honesty Ledger

| Tier | Scope | Verified Details |
| --- | --- | --- |
| **Tier 1 · Directly Executed on Local Hardware / CI** | Deterministic datasets, Hybrid RAG, CPU OCR, LangGraph/Fallback agent, FP16 LoRA & 4-bit QLoRA on NVIDIA GTX 1650 Ti (4 GiB, CUDA 12.4), FastAPI RBAC/XSS/redaction, SQLite migrations & fault injection, Playwright Chromium E2E, and Docker BuildKit + Compose Mailpit CI jobs. | Verified in archived local QA logs and GitHub Actions receipts (note: `1f0b867` hosted CI is `3/7` green — not passing overall). |
| **Tier 2 · Offline Substitutes (Synthetic Sandbox)** | PayViet wallet policies, accounts, transactions, receipts (`seed=20260754` / `20260902`), `SimulatedLedger`, and loopback Mailpit / SQLite outbox. | Zero connection to real banking cores, Gmail, Telegram, or paid external LLM APIs. |
| **Tier 3 · Host-Constrained or Pending Items** | Native `vLLM` server (blocked on local Windows/CUDA 12.4 driver; HTTP client tested via mock), real-user pilot studies (M9.5 20-pair & M10 3-role × 3-channel pilots are **pending**), M10 v15 blind test (**sealed at 0 runs**), and M10 `1f0b867` unresolved defects (6 anaphora cases, 118 unclassified legacy citation deltas, Mailpit independent QA SMTP timeout). | Explicitly flagged as unverified/unaccepted rather than claimed complete. |
