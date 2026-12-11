# PayViet AI Copilot

PayViet is a Vietnamese-language fintech prototype. The complete private application connects a guarded agent workflow to account-scoped ledger tools, receipt extraction and versioned human approval. This source selection covers the policy retrieval path. The public Email Agent V1 repository represents a separate, earlier project snapshot.

## Follow a query

1. The request declares the principal and time of the case. Eligibility checks restrict the policy versions available to retrieval.
2. The lexical branch tokenizes Vietnamese text for BM25. The hybrid configuration combines lexical and multilingual E5 rankings at clause level using reciprocal rank fusion.
3. A cross-encoder reranks the shortlist. The response guard can abstain, and accepted evidence carries document, version and span identifiers.

Start with `src/email_agent_v2/rag/retrieve.py`, then read `lexical.py`, `ranking.py`, `eligibility.py` and `guard.py` in the same directory. The excerpt includes request/response contracts and the index, embedding and reranking backends. Model assets, policy documents, API service, M10 application and fixtures stay in the private repository. The excerpt is intended for source review; reproducing the full benchmark requires those authorized inputs.

## Recorded M2 results

The index contained 240 clauses from 40 policy documents. There were 40 synthetic development queries. Of these, 34 were policy-judged (including the 20 core answerable queries) and six probed missing evidence.

| Metric and cohort | BM25 | Hybrid + reranker |
|---|---:|---:|
| nDCG@5 on 20 core queries | 0.519 | 0.725 |
| nDCG@5 on 34 policy-judged queries | 0.305 | 0.439 |

The broader cohort matters when interpreting the headline result. Inspect the unrounded values in [m2-evidence.json](m2-evidence.json), projected from the recorded ablation at revision `1f0b867`. The figures describe retrieval quality on development data. They do not measure resolution accuracy or customer impact.

## Prototype status

M10 at `1f0b867` did not pass portfolio acceptance. The pinned QA suite passed 37 of 49 cases. Independent delivery checks had mixed outcomes, and four of seven hosted CI jobs failed. M2 retrieval results belong to an earlier milestone. PR #17 and M10 remain outside this source selection.

## Internal M10 prototype walkthrough

```mermaid
flowchart TD
    A[Customer portal, sandbox email or hotline] --> B[Investigation case]
    B --> C[Extract facts and identify their source]
    C --> D[Account-scoped read-only ledger lookup]
    R[Receipt OCR] --> E[Investigator reviews the evidence]
    D --> E
    E --> F[Draft a response]
    P[Policy retrieval with citations] --> F
    F --> G[Supervisor reviews this version]
    G --> H[Publish to the case or deliver to the sandbox]
```

[System architecture](docs/ARCHITECTURE_SUMMARY.md) | [Customer portal demo](media/m10-customer.webm) | [Investigation desk demo](media/m10-desk.webm)

Both recordings show synthetic cases at revision 1f0b867. Only the policy retrieval modules are included as source. The M10 application remains internal.
