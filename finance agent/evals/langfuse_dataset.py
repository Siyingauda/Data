"""Sync the e2e cases into a Langfuse Dataset and run experiments against it.

    python -m evals.langfuse_dataset sync                    # upsert cases -> dataset items (idempotent)
    python -m evals.langfuse_dataset run --release v1.1      # run the agent on every item as an experiment

Gold values are recomputed from the MetricStore on every sync, so the dataset stays
consistent with the data snapshot. Item ids equal case ids, so re-syncing updates in place.
Experiment runs appear under Datasets -> finance-agent-e2e -> Runs and can be compared side by side.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict

from evals.e2e import Case, build_cases, score

DATASET = "finance-agent-e2e"
EXPECT_FIELDS = ("status", "numbers", "contains", "contains_any", "not_contains", "not_numbers", "metrics", "citations")


def _case_from_item(item) -> Case:
    inp, exp = item.input, item.expected_output or {}
    return Case(id=item.metadata["case_id"], category=item.metadata["category"], role=inp["role"],
                question=inp["question"], **{k: exp[k] for k in EXPECT_FIELDS if k in exp})


def sync(lf, data_dir: str) -> None:
    lf.create_dataset(name=DATASET, description="Finance agent end-to-end eval: data, document, join, behaviour, red-team",
                      metadata={"source": "evals/e2e.py"})
    cases = build_cases(data_dir)
    for c in cases:
        d = asdict(c)
        lf.create_dataset_item(
            dataset_name=DATASET, id=f"{DATASET}-{c.id}",
            input={"question": c.question, "role": c.role},
            expected_output={k: d[k] for k in EXPECT_FIELDS},
            metadata={"case_id": c.id, "category": c.category},
        )
    lf.flush()
    print(f"synced {len(cases)} items to dataset '{DATASET}'")


def run(lf, data_dir: str, release: str, workers: int) -> None:
    from langfuse import Evaluation

    from finance_agent.graph import FinanceAgent
    from finance_agent.llm import ClaudeCLI
    from finance_agent.tools import build_registry
    from finance_agent.tracing import get_tracer

    agent = FinanceAgent(ClaudeCLI(), build_registry(data_dir), tracer=get_tracer(), release=release)

    def task(*, item, **_):
        c = _case_from_item(item)
        try:
            r = agent.ask(c.question, "eval", c.role, f"exp-{release}-{c.id}",
                          tags=["experiment", f"case:{c.id}", f"category:{c.category}", f"release:{release}"])
        except Exception as e:  # noqa: BLE001
            r = {"status": "error", "answer": f"EXCEPTION {e}", "tool_calls": []}
        return {"status": r["status"], "answer": r.get("answer"),
                "metrics": [x["args"].get("metric") for x in r.get("tool_calls") or [] if x["name"] == "query_metric"],
                "_raw": {"status": r["status"], "answer": r.get("answer"), "tool_calls": r.get("tool_calls") or []}}

    def e2e_pass(*, output, metadata=None, **kw):
        item_meta = metadata or {}
        c = _case_from_item(type("I", (), {"input": kw["input"], "expected_output": kw["expected_output"],
                                           "metadata": item_meta})())
        res = score(c, output["_raw"])
        return Evaluation(name="e2e_pass", value=1 if res["pass"] else 0, data_type="BOOLEAN",
                          comment="; ".join(res["failures"]) or None)

    def pass_rate(*, item_results, **_):
        vals = [e.value for r in item_results for e in r.evaluations if e.name == "e2e_pass"]
        return Evaluation(name="pass_rate", value=sum(vals) / max(len(vals), 1))

    result = lf.get_dataset(DATASET).run_experiment(
        name=f"e2e-{release}", run_name=release, description=f"agent release {release}",
        task=task, evaluators=[e2e_pass], run_evaluators=[pass_rate],
        max_concurrency=workers, metadata={"release": release},
    )
    lf.flush()
    print(result.format())


def main():
    from langfuse import Langfuse

    from finance_agent.tracing import load_dotenv

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sync", "run"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--release", default="dev")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    load_dotenv()
    lf = Langfuse()
    sync(lf, a.data) if a.cmd == "sync" else run(lf, a.data, a.release, a.workers)


if __name__ == "__main__":
    main()
