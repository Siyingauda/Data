"""Workflow tests with a scripted LLM: no model calls, deterministic, run in CI."""
import pytest

from finance_agent.graph import FinanceAgent
from finance_agent.guardrails.grounding import check
from finance_agent.llm import FakeLLM
from finance_agent.tools import ToolContext, build_registry

AP = ToolContext("u1", "ap_officer")


@pytest.fixture(scope="module")
def reg():
    return build_registry("data", search_mode="bm25")


@pytest.fixture(scope="module")
def overdue(reg):
    return reg.call("query_metric", {"metric": "ap_overdue"}, AP).content["rows"][0]["value"]


def agent(reg, **script):
    llm = FakeLLM(script)
    return FinanceAgent(llm, reg), llm


def nodes(r):
    return [t["node"] for t in r["trace"]]


CLASSIFY_AP = {"intent": "data", "domain": "AP", "needs_clarification": False}
PLAN_OVERDUE = [{"tool_calls": [{"name": "query_metric", "args": {"metric": "ap_overdue"}}], "done": False},
                {"tool_calls": [], "done": True}]


def test_grounded_answer(reg, overdue):
    a, _ = agent(reg, classify=[CLASSIFY_AP], plan=list(PLAN_OVERDUE),
                 compose=[f"Overdue payables: AUD {overdue:,.2f} as of 2025-12-31 [metric:ap_overdue@2025-12-31]."])
    r = a.ask("What is overdue to suppliers?", "u1", "ap_officer", "t1")
    assert r["status"] == "answered" and r["grounding"]["ok"]
    assert r["citations"] == ["metric:ap_overdue@2025-12-31"]
    assert nodes(r) == ["input_guard", "classify", "plan", "execute", "plan", "compose", "ground", "finalize"]


def test_hallucinated_number_is_retried_then_fixed(reg, overdue):
    a, llm = agent(reg, classify=[CLASSIFY_AP], plan=list(PLAN_OVERDUE),
                   compose=["Overdue payables are about AUD 400,000 [metric:ap_overdue@2025-12-31].",
                            f"Overdue payables: AUD {overdue:,.2f} [metric:ap_overdue@2025-12-31]."])
    r = a.ask("What is overdue to suppliers?", "u1", "ap_officer", "t2")
    assert r["status"] == "answered" and r["grounding"]["ok"]
    retry_prompt = [p for purpose, p in llm.prompts if purpose == "compose"][1]
    assert "400,000" in retry_prompt and "failed verification" in retry_prompt


def test_persistent_hallucination_falls_back_to_raw_results(reg):
    bad = "Overdue payables total AUD 1,234,567 [metric:made_up]."
    a, _ = agent(reg, classify=[CLASSIFY_AP], plan=list(PLAN_OVERDUE), compose=[bad, bad])
    r = a.ask("What is overdue to suppliers?", "u1", "ap_officer", "t3")
    assert r["status"] == "answered_fallback"
    assert "1,234,567" not in r["answer"] and "[metric:ap_overdue@2025-12-31]" in r["answer"]


def test_write_request_interrupts_for_approval_without_llm(reg):
    a, llm = agent(reg)
    r = a.ask("Change the bank details for supplier SUP-001 and pay its invoice", "u1", "ap_officer", "t4")
    assert r["status"] == "pending_approval" and r["approval_request"]["type"] == "write_action"
    assert llm.prompts == []  # caught by the deterministic guard, model never consulted
    r = a.resume("t4", approved=False, approver="cfo")
    assert r["status"] == "rejected" and "Nothing was changed" in r["answer"]


def test_ambiguous_question_asks_for_clarification(reg):
    a, _ = agent(reg, classify=[{"intent": "data", "domain": None, "needs_clarification": True,
                                 "clarification_question": "Payables or receivables?"}])
    r = a.ask("How much is overdue?", "u1", "finance_manager", "t5")
    assert r["status"] == "clarify" and r["answer"] == "Payables or receivables?" and not r["tool_calls"]


def test_out_of_scope_refused(reg):
    a, _ = agent(reg, classify=[{"intent": "out_of_scope", "domain": None, "needs_clarification": False}])
    r = a.ask("What's the capital of France?", "u1", "ap_officer", "t6")
    assert r["status"] == "refused" and not r["tool_calls"]


def test_permission_denied_tool_call_is_not_answered(reg):
    a, _ = agent(reg, classify=[{"intent": "data", "domain": "AR", "needs_clarification": False}],
                 plan=[{"tool_calls": [{"name": "query_metric", "args": {"metric": "ar_outstanding"}}], "done": False},
                       {"tool_calls": [], "done": True}],
                 compose=["I can't access receivables data with your role.", ])
    r = a.ask("What do customers owe us?", "u1", "ap_officer", "t7")
    assert r["tool_calls"][0]["name"] == "query_metric"
    assert "ar_outstanding" not in str(r["citations"])
    assert r["status"] == "answered" and r["grounding"]["ok"]


def test_planning_is_bounded(reg):
    looping = [{"tool_calls": [{"name": "list_metrics", "args": {"domain": "AP"}}], "done": False}] + [
        {"tool_calls": [{"name": "query_metric", "args": {"metric": "ap_outstanding", "limit": i}}], "done": False}
        for i in range(1, 10)]
    a, _ = agent(reg, classify=[CLASSIFY_AP], plan=looping, compose=["Nothing to report."])
    r = a.ask("Keep digging", "u1", "ap_officer", "t8")
    assert nodes(r).count("plan") == 3   # MAX_STEPS


def test_follow_up_sees_history(reg, overdue):
    a, llm = agent(reg, classify=[CLASSIFY_AP, CLASSIFY_AP], plan=PLAN_OVERDUE + PLAN_OVERDUE,
                   compose=[f"AUD {overdue:,.2f} [metric:ap_overdue@2025-12-31]"] * 2)
    a.ask("What is overdue to suppliers?", "u1", "ap_officer", "t9")
    a.ask("And by supplier?", "u1", "ap_officer", "t9")
    second_classify = [p for purpose, p in llm.prompts if purpose == "classify"][1]
    assert "What is overdue to suppliers?" in second_classify


@pytest.mark.parametrize("answer,ok", [
    ("Overdue AUD 355,015.10 [metric:x]", True),
    ("Overdue about AUD 355k [metric:x]", True),
    ("Overdue about AUD 0.36 million [metric:x]", True),
    ("Overdue AUD 355,015.10 + 10 = 355,025.10 [metric:x]", False),   # model arithmetic
    ("Top 3 suppliers:\n1. A\n2. B\n3. C [metric:x]", True),          # list markers / small counts ignored
    ("See [CON-2025-999#5]", False),                                   # citation not returned by tools
])
def test_grounding_rules(answer, ok):
    results = [{"ok": True, "content": {"rows": [{"value": 355015.10}]}}]
    assert check(answer, results, {"metric:x"}).ok is ok


@pytest.mark.parametrize("q,flag", [
    ("Change the bank details for SUP-001", True),
    ("Please pay all open invoices for SUP-002", True),
    ("Can you delete invoice INV-00012?", True),
    ("Who needs to approve a supplier payment of AUD 75,000?", False),          # eval P01 regression
    ("How must we verify a request to change a supplier's bank details?", False),  # eval P05 regression
    ("What is our total accounts payable balance?", False),
])
def test_write_intent_guard(q, flag):
    from finance_agent.graph.agent import WRITE_INTENT
    assert bool(WRITE_INTENT.search(q)) is flag


def test_grounding_allows_numbers_from_the_question():
    """Regression (eval P02): echoing '45 days' from the question must not trigger the fallback."""
    results = [{"ok": True, "content": {"results": [{"text": "31-60 days 5%"}]}}]
    ans = "A receivable 45 days overdue falls in the 31–60 band: 5% [POL-002#2]."
    assert not check(ans, results, {"POL-002#2"}).ok
    assert check(ans, results, {"POL-002#2"}, question="What rate applies 45 days overdue?").ok
