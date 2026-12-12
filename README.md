# PayViet AI Copilot

A customer asks a payment support team to check a transaction. Which policy applied on the transaction date? Can this reviewer see it? Can they trace the answer back to the exact clause?

I built PayViet after my internship to explore these questions. **Run the retrieval module here** or watch the internal investigation workflow below. The two demonstrations use fictional data.

[CPU quick start](#run-the-retriever) · [M2 results](#retrieval-results) · [Architecture](docs/ARCHITECTURE_SUMMARY.md) · [Earlier email agent](https://github.com/tantdna2/email-agent-v1)

| Customer portal · 25 s | Investigation desk · 41 s |
|---|---|
| [![Customer submits a payment inquiry](media/customer.png)](media/customer.mp4) | [![Supervisor opens the matching case](media/desk.png)](media/desk.mp4) |
| [MP4](media/customer.mp4) · [Original WebM](media/m10-customer.webm) | [MP4](media/desk.mp4) · [Original WebM](media/m10-desk.webm) |

<details>
<summary>Watch both accelerated previews on GitHub</summary>

A customer selects a transaction, opens an inquiry and follows the case.

![Customer workflow](media/customer.gif)

The desk reviews evidence and the proposed response. The full desk recording begins with about five seconds of loading.

![Investigation workflow](media/desk.gif)

</details>

For full playback, [download the ZIP](https://github.com/tantdna2/payviet-ai-copilot/archive/refs/heads/main.zip), extract it and open [media/watch.html](media/watch.html) locally in Chrome or Edge. It plays the MP4 copies from disk with no server or external services.

## Run the retriever

Use Python 3.11+ in a fresh virtual environment. Only the install needs network access.

```sh
python -m pip install -r requirements.txt
python demo.py
python demo.py --day 2025-12-31
python demo.py --query astronomy
python -m unittest discover -s tests -v
```

The default query, “Tra soát giao dịch chuyển tiền”, returns the `transfer` clause first. Inspect `branch_ranks` and the quote's half-open character offsets. The second request predates the policy and returns `no_eligible_candidates`. The third has no supporting evidence and returns `low_confidence`. Compare `--role viewer` and `--role supervisor` to see how the candidate pool changes.

[The example](demo.py) runs the repository's index, BM25, fusion, eligibility, reranking interface, abstention and citation checks on four invented clauses. Its deterministic fixture substitutes 128-dimensional token hashes and token overlap for the learned models. It returns evidence, without generating a reply. The [tests](tests/test_demo.py) exercise all four retrieval modes, access and date filters, abstention and citation tampering.

## From query to verified evidence

```mermaid
flowchart TD
    Q[Query + principal + case date] --> E[Filter tenant, date and access level]
    E --> B[Vietnamese BM25]
    E --> D[Dense cosine search]
    B --> F[Reciprocal rank fusion by clause]
    D --> F
    F --> R[Rerank shortlist and language candidates]
    R --> C[Check evidence and source spans]
    C --> A[Return citations]
    C --> X[Abstain]
```

1. [Eligibility](src/email_agent_v2/rag/eligibility.py) restricts both retrieval branches. The [lexical index](src/email_agent_v2/rag/lexical.py) calculates BM25 statistics within that scope and preserves accented and folded Vietnamese terms.
2. [Retrieval](src/email_agent_v2/rag/retrieve.py) collapses overlapping windows to parent clauses. Reranking adds up to ten dense candidates per language to the top 20 fused clauses. This can change which clauses enter the top five.
3. The [guard](src/email_agent_v2/rag/guard.py) checks for conflicting claims and weak support. [Citation verification](src/email_agent_v2/rag/citations.py) compares the version, offsets, text and SHA-256 digest against the pinned snapshot.

The [learned backend](src/email_agent_v2/rag/backends.py) uses cached multilingual E5-small and mMARCO MiniLM snapshots. Its optional dependencies include PyTorch, sentence-transformers, rank-bm25 and qdrant-client. Model weights and private benchmark inputs are excluded.

## Retrieval results

M2 indexed **240 clauses from 40 documents**. Of 40 synthetic development queries, 34 received policy relevance judgments, including 20 core answerable cases. Six additional probes tested missing evidence. Each metric below uses a cutoff of five.

| Method | Core recall | Core MRR | Core nDCG | Judged recall | Judged MRR | Judged nDCG |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | .592 | .562 | .519 | .348 | .330 | .305 |
| Dense | .658 | .377 | .443 | .475 | .253 | .306 |
| Hybrid | .758 | .672 | .667 | **.505** | .418 | .424 |
| Hybrid + reranking | **.775** | **.731** | **.725** | .485 | **.437** | **.439** |

Reranking raised core nDCG@5 from **0.519 to 0.725** compared with BM25. On the broader 34-query cohort, it improved ordering over hybrid search while recall fell from 0.505 to 0.485. For a reviewer looking for every relevant clause, that trade-off matters. [Recorded M2 ablation](m2-evidence.json) contains the underlying values. These scores measure development retrieval quality, independent of the CPU example and M10 acceptance.

## How retrieval fits into the internal M10 prototype

```mermaid
flowchart LR
    A[FastAPI case intake] --> B[LangGraph investigation]
    B --> C[Read-only ledger]
    B --> D[Receipt OCR]
    B --> E[Policy retrieval]
    C --> F[Reconcile facts]
    D --> F
    F --> G[Draft with citations]
    E --> G
    G --> H[Supervisor approves a specific version]
    H --> I[SQLite outbox and sandbox delivery]
```

**M10 at `1f0b867` remains an unaccepted prototype.** Its pinned QA suite passed 37/49 cases. Six cases involving references to a previously mentioned transaction exposed ambiguity. Delivery checks were mixed and only three of seven hosted CI jobs passed. The [architecture notes](docs/ARCHITECTURE_SUMMARY.md) explain the approval fence, failure modes and validation boundaries. Only the retrieval implementation and contracts ship here. The videos document the internal application.
