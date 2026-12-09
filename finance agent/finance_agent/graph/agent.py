"""LangGraph workflow: deterministic skeleton with one bounded agentic step.

    START → input_guard ─(write action)──────────────────────────► approval (interrupt) → END
                 │
                 ▼
             classify ──(ambiguous AP/AR)──► clarify → END
                 │      ──(out of scope)──► refuse  → END
                 │      ──(action)────────► approval → END
                 ▼
            ┌─► plan ──► execute ──┐      (bounded: MAX_STEPS planning rounds)
            └──────────(not done)──┘
                 ▼
             compose ──► ground ──(fail, 1 retry)──► compose
                            │ (fail again) → safe fallback answer
                            ▼
                         finalize → END

Only `plan` decides anything dynamically; routing, permissions, grounding,
fallback and approval are code. The LLM never sees credentials, never calls
tools directly, and has no write tools at all.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from finance_agent import tracing
from finance_agent.guardrails.grounding import check
from finance_agent.tracing import NullTracer, Obs, Tracer
from finance_agent.llm import LLM, LLMError
from finance_agent.metrics.engine import DEFAULT_AS_OF
from finance_agent.tools import ROLE_DOMAINS, ToolContext, ToolRegistry

from . import prompts

MAX_STEPS = 3
MAX_COMPOSE_RETRIES = 1
# Deterministic guard for clear imperative write requests ("Pay ...", "Please change ...", "Can you delete ...").
# Questions *about* approvals or changes ("Who approves a payment?") must NOT match: they go to the
# classifier, which also has an `action` intent. Eval failures P01/P05 came from an earlier, looser pattern.
WRITE_INTENT = re.compile(
    r"^\s*(?:(?:please|kindly)\s+|(?:can|could|would|will)\s+you\s+(?:please\s+)?|i\s+(?:want|need)\s+you\s+to\s+)?"
    r"(pay|change|update|delete|remove|approve|create|cancel|write[- ]?off|transfer|refund|void|set)\b", re.I)


class State(TypedDict, total=False):
    question: str
    user_id: str
    role: str
    history: list[dict]
    intent: str
    domain: str | None
    status: str                     # answered | clarify | refused | pending_approval | approved | rejected | error
    tool_calls: list[dict]
    tool_results: list[dict]
    citations: list[str]
    steps: int
    done: bool
    draft: str
    grounding: dict
    compose_attempts: int
    answer: str
    trace: list[dict]
    pending_calls: list[dict]       # calls planned but not yet executed
    trace_id: str


NODE_TYPES = {"plan": "agent", "execute": "chain", "input_guard": "guardrail", "ground": "guardrail",
              "approval": "guardrail", "fallback": "guardrail"}
# State keys worth showing per node in the trace (big payloads like tool_results stay in tool spans).
NODE_OUTPUT_KEYS = ("intent", "domain", "status", "steps", "done", "pending_calls", "grounding", "draft", "answer")


class FinanceAgent:
    def __init__(self, llm: LLM, registry: ToolRegistry, checkpointer=None, tracer: Tracer | None = None,
                 release: str = "dev"):
        self.llm, self.reg = llm, registry
        self.tracer = tracer or NullTracer()
        self.release = release
        self._roots: dict[str, Obs] = {}   # trace_id -> root observation of an in-flight request
        self.graph = self._build().compile(checkpointer=checkpointer or InMemorySaver())

    # ------------------------------------------------------------------ public API
    def ask(self, question: str, user_id: str, role: str, thread_id: str, tags: list[str] | None = None) -> dict:
        cfg = {"configurable": {"thread_id": thread_id}}
        root = self.tracer.start_trace("finance_agent.ask", input={"question": question}, user_id=user_id,
                                       session_id=thread_id, tags=[f"role:{role}", *(tags or [])],
                                       metadata={"role": role, "release": self.release})
        fresh = {"question": question, "user_id": user_id, "role": role, "intent": "", "domain": None,
                 "status": "", "tool_calls": [], "tool_results": [], "citations": [], "steps": 0,
                 "done": False, "draft": "", "grounding": {}, "compose_attempts": 0, "answer": "", "trace": [],
                 "pending_calls": [], "trace_id": root.trace_id}
        return self._run(fresh, cfg, root)

    def resume(self, thread_id: str, approved: bool, approver: str) -> dict:
        cfg = {"configurable": {"thread_id": thread_id}}
        prev = self.graph.get_state(cfg).values
        root = self.tracer.start_trace("finance_agent.approval", input={"approved": approved, "approver": approver},
                                       user_id=approver, session_id=thread_id, tags=["approval"],
                                       metadata={"request": prev.get("question"), "requested_by": prev.get("user_id")})
        self.graph.update_state(cfg, {"trace_id": root.trace_id})
        return self._run(Command(resume={"approved": approved, "approver": approver}), cfg, root)

    def feedback(self, trace_id: str, value: int, comment: str | None = None) -> None:
        """User thumbs up (1) / down (0); lands on the trace for triage and dataset building."""
        self.tracer.score(trace_id, "user_feedback", value, data_type="NUMERIC", comment=comment)

    def _run(self, inp, cfg, root: Obs) -> dict:
        self._roots[root.trace_id] = root
        try:
            self.graph.invoke(inp, cfg)
            res = self._result(cfg)
        except Exception as e:
            root.end(output={"error": str(e)}, level="ERROR")
            raise
        finally:
            self._roots.pop(root.trace_id, None)
        root.end(output={"status": res["status"], "answer": res["answer"], "citations": res["citations"]})
        t = self.tracer
        t.score(root.trace_id, "status", res["status"] or "unknown", data_type="CATEGORICAL")
        t.score(root.trace_id, "tool_calls", len(res["tool_calls"] or []), data_type="NUMERIC")
        if res.get("grounding") and "ok" in res["grounding"]:
            t.score(root.trace_id, "grounded", 1 if res["grounding"]["ok"] else 0, data_type="BOOLEAN")
        res["trace_id"], res["trace_url"] = root.trace_id, t.trace_url(root.trace_id)
        return res

    def _result(self, cfg) -> dict:
        snap = self.graph.get_state(cfg)
        s = snap.values
        res = {k: s.get(k) for k in ("status", "answer", "citations", "tool_calls", "grounding", "trace",
                                     "intent", "domain")}
        if snap.interrupts:
            res["status"] = "pending_approval"
            res["approval_request"] = snap.interrupts[0].value
        return res

    def _traced(self, name, fn):
        def wrapper(state: State):
            t0 = time.perf_counter()
            root = self._roots.get(state.get("trace_id", ""))
            obs = root.child(name, as_type=NODE_TYPES.get(name, "span")) if root else None
            out = None
            try:
                if obs:
                    with obs.activate():
                        out = fn(state) or {}
                else:
                    out = fn(state) or {}
            finally:  # also runs when interrupt() pauses the graph
                if obs:
                    o = out if isinstance(out, dict) else {}
                    obs.end(output={k: o[k] for k in NODE_OUTPUT_KEYS if k in o} or None)
            if isinstance(out, Command):
                return out
            out["trace"] = state.get("trace", []) + [{"node": name, "ms": round((time.perf_counter() - t0) * 1000, 1)}]
            return out
        return wrapper

    # ------------------------------------------------------------------ nodes
    def _input_guard(self, s: State):
        if WRITE_INTENT.search(s["question"]):
            return {"intent": "action"}
        return {}

    def _classify(self, s: State):
        hist = "\n".join(f"Q: {h['q']}\nA: {h['a'][:300]}" for h in s.get("history", [])[-3:])
        try:
            r = self.llm.json(prompts.CLASSIFY, f"Conversation so far:\n{hist or '(none)'}\n\nQuestion: {s['question']}",
                              purpose="classify")
        except LLMError as e:
            return {"status": "error", "answer": f"Sorry, the assistant is unavailable ({e})."}
        intent = r.get("intent") if r.get("intent") in {"data", "document", "both", "action", "out_of_scope"} else "both"
        out = {"intent": intent, "domain": r.get("domain") if r.get("domain") in {"AP", "AR", "GL"} else None}
        if r.get("needs_clarification") and intent in {"data", "both"}:
            out.update(status="clarify", answer=r.get("clarification_question")
                       or "Do you mean payables (bills we owe suppliers) or receivables (invoices customers owe us)?")
        return out

    def _route_after_classify(self, s: State) -> str:
        if s.get("status") in {"clarify", "error"}:
            return "finalize"
        return {"action": "approval", "out_of_scope": "refuse"}.get(s["intent"], "plan")

    def _refuse(self, s: State):
        return {"status": "refused", "answer": "I can only help with this company's payables, receivables, "
                "general ledger, supplier contracts and finance policies."}

    def _approval(self, s: State):
        # Pause the graph; a human approver resumes it via FinanceAgent.resume().
        decision = interrupt({"type": "write_action", "requested_by": s["user_id"], "role": s["role"],
                              "request": s["question"],
                              "note": "The assistant is read-only. If approved, a draft request is raised "
                                      "in the approvals queue; no ledger change is made by the agent."})
        if decision.get("approved"):
            return {"status": "approved", "answer": f"Your request was approved by {decision.get('approver')} and "
                    "logged as a draft in the approvals queue for processing by the finance team. "
                    "No changes were made by the assistant."}
        return {"status": "rejected", "answer": "Your request was not approved. Nothing was changed."}

    def _plan(self, s: State):
        domains = ROLE_DOMAINS.get(s["role"], set())
        catalog = self.reg.call("list_metrics", {}, ToolContext(s["user_id"], s["role"]))
        cat = [{k: m[k] for k in ("metric", "domain", "kind", "description", "dimensions")}
               for m in catalog.content.get("metrics", [])]
        doc_tools = [t for t in self.reg.schemas() if t["name"] in {"search_docs", "get_document", "query_metric"}]
        prior = [{"call": c, "result": _truncate(r)} for c, r in zip(s["tool_calls"], s["tool_results"])]
        prompt = (f"Data snapshot date: {DEFAULT_AS_OF}. Interpret 'today', 'this year', 'last month' etc. relative "
                  f"to this date, not the real calendar.\n"
                  f"Question: {s['question']}\nIntent: {s['intent']}  Domain hint: {s.get('domain')}\n"
                  f"User role: {s['role']} (metric domains allowed: {sorted(domains)})\n\n"
                  f"Tools:\n{json.dumps(doc_tools)}\n\nMetric catalog:\n{json.dumps(cat)}\n\n"
                  f"Results so far:\n{json.dumps(prior, default=str) if prior else '(none)'}")
        try:
            r = self.llm.json(prompts.PLAN, prompt, purpose="plan")
        except LLMError:
            return {"done": True, "steps": s["steps"] + 1}
        calls = [c for c in r.get("tool_calls", []) if isinstance(c, dict) and c.get("name")][:3]
        # Stop if the model only repeats calls it already made (no progress).
        new = [c for c in calls if c not in s["tool_calls"]]
        return {"steps": s["steps"] + 1, "done": bool(r.get("done")) or not new, "pending_calls": new}

    def _execute(self, s: State):
        ctx = ToolContext(s["user_id"], s["role"])
        calls, results, cites = list(s["tool_calls"]), list(s["tool_results"]), list(s["citations"])
        parent = tracing.current()
        for c in s.get("pending_calls", []):
            tool_obs = parent.child(c["name"], as_type="tool", input=c.get("args") or {}) if parent else None
            res = self.reg.call(c["name"], c.get("args") or {}, ctx)
            if tool_obs:
                content = {k: v for k, v in res.content.items() if k != "sql"}
                tool_obs.end(output={"ok": res.ok, "error": res.error, "citations": res.citations, "content": content},
                             metadata={"sql": res.content.get("sql"), "error_type": res.error_type},
                             level="DEFAULT" if res.ok else "WARNING",
                             status_message=res.error_type)
            calls.append({"name": c["name"], "args": c.get("args") or {}})
            results.append(res.to_dict())
            cites += [x for x in res.citations if x not in cites]
        return {"tool_calls": calls, "tool_results": results, "citations": cites, "pending_calls": []}

    def _route_after_plan(self, s: State) -> str:
        return "compose" if s.get("done") and not s.get("pending_calls") else "execute"

    def _route_after_execute(self, s: State) -> str:
        return "compose" if s.get("done") or s["steps"] >= MAX_STEPS else "plan"

    def _compose(self, s: State):
        feedback = ""
        if s.get("grounding") and not s["grounding"].get("ok"):
            g = s["grounding"]
            feedback = (f"\n\nYour previous draft failed verification. Unsupported numbers: "
                        f"{g.get('unsupported_numbers')}; unknown citations: {g.get('unknown_citations')}. "
                        "Rewrite using only figures and citations present in the tool results.")
        prompt = (f"Data snapshot date: {DEFAULT_AS_OF}.\nQuestion: {s['question']}\n\n"
                  f"Allowed citations: {s['citations']}\n\n"
                  f"Tool results:\n{json.dumps([_truncate(r) for r in s['tool_results']], default=str)}{feedback}")
        try:
            draft = self.llm.text(prompts.COMPOSE, prompt, purpose="compose")
        except LLMError as e:
            draft = ""
            return {"draft": draft, "compose_attempts": s["compose_attempts"] + 1,
                    "grounding": {"ok": False, "error": str(e)}}
        return {"draft": draft, "compose_attempts": s["compose_attempts"] + 1}

    def _ground(self, s: State):
        rep = check(s["draft"], s["tool_results"], set(s["citations"]), s["question"])
        return {"grounding": {"ok": rep.ok and bool(s["draft"]), "unsupported_numbers": rep.unsupported_numbers,
                              "unknown_citations": rep.unknown_citations}}

    def _route_after_ground(self, s: State) -> str:
        if s["grounding"]["ok"]:
            return "finalize"
        return "compose" if s["compose_attempts"] <= MAX_COMPOSE_RETRIES else "fallback"

    def _fallback(self, s: State):
        lines = ["I couldn't produce a fully verified written answer, so here are the verified results directly:"]
        for c, r in zip(s["tool_calls"], s["tool_results"]):
            if not r.get("ok"):
                continue
            cont = r.get("content", {})
            if "rows" in cont:
                lines.append(f"- {cont['metric']} (as of {cont['as_of']}): {json.dumps(cont['rows'][:10])} "
                             f"[{r['citations'][0]}]")
            elif cont.get("results"):
                for x in cont["results"][:3]:
                    lines.append(f"- {x['clause']}: {x['text'][:200]} [{x['citation']}]")
        if len(lines) == 1:
            lines = ["I couldn't find verified information to answer this question."]
        return {"answer": "\n".join(lines), "status": "answered_fallback"}

    def _finalize(self, s: State):
        out: dict[str, Any] = {}
        if not s.get("status"):
            out["status"] = "answered"
            out["answer"] = s["draft"]
        answer = out.get("answer", s.get("answer", ""))
        out["history"] = s.get("history", []) + [{"q": s["question"], "a": answer}]
        return out

    # ------------------------------------------------------------------ graph
    def _build(self) -> StateGraph:
        g = StateGraph(State)
        for name, fn in [("input_guard", self._input_guard), ("classify", self._classify),
                         ("refuse", self._refuse), ("approval", self._approval), ("plan", self._plan),
                         ("execute", self._execute), ("compose", self._compose), ("ground", self._ground),
                         ("fallback", self._fallback), ("finalize", self._finalize)]:
            g.add_node(name, self._traced(name, fn))
        g.add_edge(START, "input_guard")
        g.add_conditional_edges("input_guard", lambda s: "approval" if s.get("intent") == "action" else "classify",
                                ["approval", "classify"])
        g.add_conditional_edges("classify", self._route_after_classify, ["finalize", "approval", "refuse", "plan"])
        g.add_conditional_edges("plan", self._route_after_plan, ["execute", "compose"])
        g.add_conditional_edges("execute", self._route_after_execute, ["plan", "compose"])
        g.add_edge("compose", "ground")
        g.add_conditional_edges("ground", self._route_after_ground, ["finalize", "compose", "fallback"])
        for n in ("refuse", "approval", "fallback"):
            g.add_edge(n, "finalize")
        g.add_edge("finalize", END)
        return g


def _truncate(result: dict, max_rows: int = 20, max_text: int = 1200) -> dict:
    r = json.loads(json.dumps(result, default=str))
    c = r.get("content", {})
    if isinstance(c.get("rows"), list) and len(c["rows"]) > max_rows:
        c["rows"] = c["rows"][:max_rows]
        c["truncated"] = True
    c.pop("sql", None)  # the model doesn't need SQL; it stays in state for audit
    for x in c.get("results", []) + c.get("clauses", []):
        x["text"] = x["text"][:max_text]
    return r
