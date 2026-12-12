"""Offline retrieval on invented clauses. No account, model or service required."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from email_agent_v2.rag.citations import parse_policies
from email_agent_v2.rag.index import RagIndex
from email_agent_v2.rag.models import RetrievalRequest
from email_agent_v2.rag.retrieve import RagRetriever

QUERY = "Tra soát giao dịch chuyển tiền"
MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


def synthetic_index():
    clauses = [
        ("transfer", "Tra soát giao dịch chuyển tiền cần mã tham chiếu.", "public"),
        ("receipt", "Biên nhận có ngày và số tiền.", "public"),
        ("duplicate", "Ghi nhận hai lần trừ tiền trong cùng một yêu cầu.", "support"),
        ("escalate", "Tra soát giao dịch chuyển tiền theo quy trình quản lý.", "supervisor"),
    ]
    doc = dict(schema_version="1.0", doc_id="demo", family_id="help",
               domain="p2p_transfer_disputes", language="vi", title="Hỗ trợ",
               effective_from="2026-01-01", effective_to=None, status="active",
               version=1, access_level="public", tenant_scope="sandbox",
               sections=[dict(section_id="help", ordinal=1, heading="Hướng dẫn",
                              clauses=[dict(clause_id=key, ordinal=i, heading=key,
                                            text=text, access_level=access)
                                       for i, (key, text, access) in enumerate(clauses, 1)])])
    raw = json.dumps(doc, ensure_ascii=False).encode("utf-8")
    return RagIndex(raw, parse_policies(raw), "fixture")


def search(index, query=QUERY, role="reviewer", day="2026-03-01",
           mode="hybrid_rerank", tenant="sandbox"):
    request = RetrievalRequest(
        args=dict(query=query, language="vi"), mode=mode, as_of=day,
        principal=dict(principal_id="demo", tenant_scope=tenant, mailbox_id="inbox",
                       role=role, permitted_accounts=[]))
    return RagRetriever(index).search(request)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default=QUERY)
    parser.add_argument("--role", choices=["viewer", "reviewer", "supervisor"], default="reviewer")
    parser.add_argument("--day", default="2026-03-01")
    parser.add_argument("--mode", choices=MODES, default="hybrid_rerank")
    with synthetic_index() as index:
        result = search(index, **vars(parser.parse_args()))
        print(result.model_dump_json(indent=2))
