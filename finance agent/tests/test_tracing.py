"""Trace structure: one trace per question; nodes under the root; LLM generations
and tool calls under the node that made them; spans closed even on interrupt."""
import json

import pytest

from finance_agent.graph import FinanceAgent
from finance_agent.llm import FakeLLM
from finance_agent.tools import ToolContext, build_registry
from finance_agent.tracing import JsonlTracer


@pytest.fixture(scope="module")
def reg():
    return build_registry("data", search_mode="bm25")


def events(tracer):
    return [json.loads(l) for l in tracer.path.read_text().splitlines()]


def test_trace_tree_for_answered_question(reg, tmp_path):
    v = reg.call("query_metric", {"metric": "ap_overdue"}, ToolContext("u", "ap_officer")).content["rows"][0]["value"]
    llm = FakeLLM({"classify": [{"intent": "data", "domain": "AP", "needs_clarification": False}],
                   "plan": [{"tool_calls": [{"name": "query_metric", "args": {"metric": "ap_overdue"}}], "done": False},
                            {"tool_calls": [], "done": True}],
                   "compose": [f"AUD {v:,.2f} [metric:ap_overdue@2025-12-31]"]})
    tr = JsonlTracer(tmp_path)
    r = FinanceAgent(llm, reg, tracer=tr).ask("Overdue payables?", "u1", "ap_officer", "s1")
    ev = events(tr)
    root = next(e for e in ev if e["event"] == "trace_start")
    assert r["trace_id"] == root["trace_id"] and root["session_id"] == "s1" and root["user_id"] == "u1"
    starts = {e["id"]: e for e in ev if e["event"] == "start"}
    nodes = [e for e in starts.values() if e["type"] not in ("generation", "tool")]
    # graph nodes hang off the root
    assert {e["name"] for e in nodes} >= {"input_guard", "classify", "plan", "execute", "compose", "ground", "finalize"}
    assert all(e["parent"] == root["id"] for e in nodes)
    # each generation is a child of the node that called the LLM; the tool is a child of execute
    gens = [e for e in starts.values() if e["type"] == "generation"]
    assert sorted(g["name"] for g in gens) == ["classify", "compose", "plan", "plan"]
    assert all(starts[g["parent"]]["name"] == g["name"] and g["metadata"]["prompt_version"] for g in gens)
    tool = next(e for e in starts.values() if e["type"] == "tool")
    assert tool["name"] == "query_metric" and starts[tool["parent"]]["name"] == "execute"
    # every observation was closed, and scores were recorded
    ended = {e["id"] for e in ev if e["event"] == "end"}
    assert set(starts) | {root["id"]} <= ended
    scores = {e["name"]: e["value"] for e in ev if e["event"] == "score"}
    assert scores == {"status": "answered", "tool_calls": 1, "grounded": 1}
    tool_end = next(e for e in ev if e["event"] == "end" and e["id"] == tool["id"])
    assert "SELECT" in tool_end["metadata"]["sql"]   # SQL kept for audit, outside the model's context


def test_interrupt_closes_spans_and_resume_is_traced(reg, tmp_path):
    tr = JsonlTracer(tmp_path)
    a = FinanceAgent(FakeLLM({}), reg, tracer=tr)
    r = a.ask("Pay all open invoices for SUP-001", "u1", "ap_officer", "s2")
    assert r["status"] == "pending_approval"
    r2 = a.resume("s2", approved=False, approver="cfo")
    ev = events(tr)
    starts = {e["id"] for e in ev if e["event"] in ("start", "trace_start")}
    assert starts <= {e["id"] for e in ev if e["event"] == "end"}
    traces = [e for e in ev if e["event"] == "trace_start"]
    assert [t["name"] for t in traces] == ["finance_agent.ask", "finance_agent.approval"]
    assert r2["trace_id"] == traces[1]["trace_id"] and r2["status"] == "rejected"


def test_feedback_score(reg, tmp_path):
    tr = JsonlTracer(tmp_path)
    a = FinanceAgent(FakeLLM({}), reg, tracer=tr)
    a.feedback("abc", 0, "wrong supplier")
    assert {"event": "score", "trace_id": "abc", "name": "user_feedback", "value": 0,
            "comment": "wrong supplier"}.items() <= events(tr)[-1].items()
