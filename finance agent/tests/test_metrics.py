"""Metric layer tests. Expected values are computed independently in plain
Python from the CSVs (the "oracle"), never by reusing the engine's SQL."""
import csv
import json
from datetime import date
from pathlib import Path

import pytest

from finance_agent.metrics.engine import MetricError, MetricStore

D = Path("data/structured")
AS_OF = "2025-12-31"


def rows(name):
    with open(D / name) as f:
        return list(csv.DictReader(f))


def is_open(r):
    return r["invoice_date"] <= AS_OF and (not r["paid_date"] or r["paid_date"] > AS_OF)


@pytest.fixture(scope="module")
def store():
    return MetricStore("data")


def test_ap_outstanding_matches_oracle(store):
    expected = sum(float(r["amount_aud"]) for r in rows("ap_invoices.csv") if is_open(r))
    assert store.query("ap_outstanding").value == pytest.approx(expected, abs=0.01)


def test_ar_overdue_matches_oracle(store):
    expected = sum(float(r["amount_aud"]) for r in rows("ar_invoices.csv") if is_open(r) and r["due_date"] < AS_OF)
    assert store.query("ar_overdue").value == pytest.approx(expected, abs=0.01)


def test_trial_balance_balances(store):
    assert store.query("tb_difference").value == pytest.approx(0, abs=0.01)


def test_subledgers_reconcile_to_gl_control_accounts(store):
    gl = {r["account_code"]: r["value"] for r in store.query("gl_balance", ["account_code"], limit=50).rows}
    assert gl["1100"] == pytest.approx(store.query("ar_outstanding").value, abs=0.01)
    assert -gl["2000"] == pytest.approx(store.query("ap_outstanding").value, abs=0.01)


def test_aging_buckets_sum_to_total(store):
    buckets = store.query("ar_outstanding", ["aging_bucket"]).rows
    assert sum(b["value"] for b in buckets) == pytest.approx(store.query("ar_outstanding").value, abs=0.05)


def test_missed_discount_matches_join_eval_gold(store):
    gold = next(json.loads(l) for l in open("data/eval/join_eval.jsonl") if '"J003"' in l)["answer"]
    got = {r["contact"]: r["value"] for r in store.query(
        "ap_missed_discount", ["contact"], period=("2025-01-01", AS_OF)).rows}
    assert got.keys() == gold.keys()
    for k, v in gold.items():
        assert got[k] == pytest.approx(v, abs=0.05)


def test_bad_debt_provision_follows_policy(store):
    rates = [(0, 0.0), (30, 0.01), (60, 0.05), (90, 0.20), (180, 0.50)]
    status = {c["customer_id"]: c["status"] for c in rows("customers.csv")}
    expected = 0.0
    for r in rows("ar_invoices.csv"):
        if not is_open(r):
            continue
        od = (date.fromisoformat(AS_OF) - date.fromisoformat(r["due_date"])).days
        rate = 1.0 if status[r["customer_id"]] == "in_administration" else next(
            (rt for lim, rt in rates if od <= lim), 1.0)
        expected += float(r["amount_aud"]) * rate
    assert store.query("ar_bad_debt_provision").value == pytest.approx(expected, abs=0.05)


def test_dso_formula(store):
    r = store.query("dso")
    num, den = r.meta["numerator"][0]["value"], r.meta["denominator"][0]["value"]
    assert r.value == pytest.approx(num / den * r.meta["days"], abs=0.1)


def test_unknown_metric_and_dimension_rejected(store):
    with pytest.raises(MetricError, match="Unknown metric"):
        store.query("revenue_magic")
    with pytest.raises(MetricError, match="not available"):
        store.query("ap_outstanding", ["account_code"])  # GL dimension on invoice metric


def test_filter_values_are_parameterised(store):
    r = store.query("ap_outstanding", filters={"department": "IT' OR '1'='1"})
    assert r.value == 0.0
    assert "OR '1'='1" not in r.sql


def test_bad_dates_rejected(store):
    with pytest.raises(MetricError):
        store.query("ap_outstanding", as_of="2025-12-31'; DROP TABLE x; --")


def test_concurrent_queries_are_isolated(store):
    """Regression: a shared DuckDB connection across threads returned wrong figures."""
    from concurrent.futures import ThreadPoolExecutor
    names = ["ap_outstanding", "ar_outstanding", "ap_overdue", "ar_overdue"] * 25
    expected = {n: store.query(n).value for n in set(names)}
    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(lambda n: (n, store.query(n).value), names))
    assert all(v == expected[n] for n, v in got)
