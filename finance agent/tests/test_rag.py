from finance_agent.rag.chunking import chunk_document, load_corpus
from finance_agent.rag.retrievers import BM25, allowed_indices, rrf

DOC = """---
doc_id: CON-TEST
supplier_name: Test Supplies Pty Ltd
access_level: restricted
---

# Supply Agreement

## 1. Parties

Between A and B.

## 5. Invoicing and Payment

Invoices are payable within 30 days.
"""


def test_chunk_per_clause_with_header():
    chunks = chunk_document(DOC)
    assert [c.chunk_id for c in chunks] == ["CON-TEST#1", "CON-TEST#5"]
    assert "Test Supplies Pty Ltd" in chunks[1].text
    assert "Test Supplies" not in chunk_document(DOC, context_header=False)[1].text


def test_rrf_rewards_agreement():
    fused = rrf([[(1, 9.0), (2, 8.0)], [(2, 0.9), (3, 0.8)]])
    assert fused[0][0] == 2


def test_permission_filter_excludes_restricted():
    chunks = load_corpus("data")
    allowed = allowed_indices(chunks, "ap_officer")
    res = BM25(chunks).search("executive bonus pool accrual", 10, allowed)
    assert all(chunks[i].meta["access_level"] == "internal" for i, _ in res)
    assert not any(chunks[i].doc_id == "POL-006" for i, _ in res)
