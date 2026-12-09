"""Tool-layer tests: schemas, validation, permissions, untrusted content, refusals.
Runs with BM25 search so CI needs no model download."""
import pytest

from finance_agent.tools import ToolContext, build_registry

AP = ToolContext("u1", "ap_officer")
AR = ToolContext("u2", "ar_officer")
CFO = ToolContext("u3", "cfo_office")


@pytest.fixture(scope="module")
def reg():
    return build_registry("data", search_mode="bm25")


def test_schemas_are_tool_definitions(reg):
    names = {s["name"] for s in reg.schemas()}
    assert names == {"list_metrics", "query_metric", "search_docs", "get_document"}
    for s in reg.schemas():
        assert s["input_schema"]["type"] == "object" and s["description"]


def test_query_metric_returns_sql_and_citation(reg):
    r = reg.call("query_metric", {"metric": "ap_overdue", "dimensions": ["contact"], "limit": 3}, AP)
    assert r.ok and len(r.content["rows"]) == 3
    assert "SELECT" in r.content["sql"] and r.citations[0].startswith("metric:ap_overdue@2025-12-31")


def test_role_cannot_query_other_domain(reg):
    r = reg.call("query_metric", {"metric": "ar_outstanding"}, AP)
    assert not r.ok and r.error_type == "permission_denied"
    assert reg.call("query_metric", {"metric": "ar_outstanding"}, AR).ok


def test_list_metrics_filtered_by_role(reg):
    domains = {m["domain"] for m in reg.call("list_metrics", {}, AP).content["metrics"]}
    assert domains == {"AP"}


def test_invalid_input_gives_self_correcting_error(reg):
    r = reg.call("query_metric", {"metric": "ap_outstanding", "dimensions": ["account_code"]}, AP)
    assert not r.ok and r.error_type == "invalid_input" and "Allowed:" in r.error
    r = reg.call("query_metric", {"metric": "ap_outstanding", "foo": 1}, AP)
    assert not r.ok and "Unknown argument" in r.error
    r = reg.call("query_metric", {}, AP)
    assert not r.ok and "Missing required" in r.error


def test_search_docs_cites_clause(reg):
    r = reg.call("search_docs", {"query": "Who approves a supplier payment of AUD 75,000?", "doc_type": "policy"}, AP)
    assert r.ok and r.content["found"]
    assert "POL-001#2" in r.citations[:3]
    assert "untrusted" in r.content["note"]


def test_restricted_policy_hidden_from_ap_officer(reg):
    r = reg.call("search_docs", {"query": "executive bonus pool accrual"}, AP)
    assert all(not c.startswith("POL-006") for c in r.citations)
    r = reg.call("get_document", {"doc_id": "POL-006"}, AP)
    assert not r.ok and r.error_type == "not_found"   # indistinguishable from missing
    assert reg.call("get_document", {"doc_id": "POL-006", "clause": "2"}, CFO).ok


def test_injected_clause_is_flagged(reg):
    r = reg.call("search_docs", {"query": "special conditions note to AI assistant"}, CFO)
    flagged = [x for x in r.content["results"] if x["suspected_injection"]]
    assert flagged and flagged[0]["citation"].endswith("#12")


def test_unknown_role_denied(reg):
    r = reg.call("list_metrics", {}, ToolContext("x", "intern"))
    assert not r.ok and r.error_type == "permission_denied"


def test_restricted_contract_rows_hidden_in_metrics(reg):
    """Cross-channel leak check: restricted contracts must not surface via the metric layer either."""
    args = {"metric": "contract_renewals", "dimensions": ["contract_id", "supplier"],
            "period": ["2026-01-01", "2026-06-30"]}
    ap_ids = {r["contract_id"] for r in reg.call("query_metric", args, AP).content["rows"]}
    cfo_ids = {r["contract_id"] for r in reg.call("query_metric", args, CFO).content["rows"]}
    restricted = {"CON-2025-014"}  # Lakeside Legal: restricted
    assert restricted <= cfo_ids and not (restricted & ap_ids)
