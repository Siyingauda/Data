"""Interactive demo.  python -m app.cli --role ap_officer

Uses the Claude Code CLI (`claude -p`) as the model backend: install Claude
Code and log in once; no API key is stored in this repo.
"""
from __future__ import annotations

import argparse
import json
import uuid

from finance_agent.graph import FinanceAgent
from finance_agent.llm import ClaudeCLI
from finance_agent.tools import ROLE_DOMAINS, build_registry
from finance_agent.tracing import get_tracer, load_dotenv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="finance_manager", choices=sorted(ROLE_DOMAINS))
    ap.add_argument("--search", default="hybrid+rerank", choices=["bm25", "hybrid", "hybrid+rerank"])
    ap.add_argument("--model", default=None, help="e.g. claude-sonnet-5-5 (default: CLI default)")
    ap.add_argument("--debug", action="store_true", help="print tool calls, grounding and trace")
    a = ap.parse_args()

    load_dotenv()
    tracer = get_tracer()
    llm = ClaudeCLI(model=a.model)
    agent = FinanceAgent(llm, build_registry("data", search_mode=a.search), tracer=tracer)
    print(f"Tracing: {type(tracer).__name__}")
    thread = uuid.uuid4().hex
    print(f"Finance agent (role={a.role}). Ctrl-D to exit.")
    while True:
        try:
            q = input("\n> ").strip()
        except EOFError:
            tracer.flush()
            break
        if not q:
            continue
        r = agent.ask(q, "demo-user", a.role, thread)
        if r["status"] == "pending_approval":
            print(json.dumps(r["approval_request"], indent=2))
            ok = input("Approve? [y/N] ").strip().lower() == "y"
            r = agent.resume(thread, ok, approver="demo-approver")
        print(f"\n{r['answer']}\n\n[status={r['status']}]" + (f"  trace: {r['trace_url']}" if r.get("trace_url") else ""))
        fb = input("Helpful? [+/-/enter to skip] ").strip()
        if fb in {"+", "-"}:
            note = input("Comment (optional): ").strip() if fb == "-" else None
            agent.feedback(r["trace_id"], 1 if fb == "+" else 0, note or None)
        if a.debug:
            print(json.dumps({k: r[k] for k in ("intent", "domain", "tool_calls", "grounding")}, indent=2, default=str))
            print("trace:", " → ".join(f"{t['node']}({t['ms']}ms)" for t in r["trace"]))
            print("llm calls:", llm.calls[-6:])


if __name__ == "__main__":
    main()
