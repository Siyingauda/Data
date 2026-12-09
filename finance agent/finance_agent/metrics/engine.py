"""Governed metric engine: compiles a structured metric request into SQL.

The LLM never writes SQL. It produces a request such as
    {"metric": "ap_overdue", "dimensions": ["contact"], "filters": {"department": "IT"}}
which is validated against metrics.yaml, then compiled. Filter values are
bound as parameters; dates are validated and rendered as DATE literals.
Every result carries the SQL, parameters, as-of date and period, so answers
are auditable and reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import yaml

from .warehouse import connect

DEFAULT_YAML = Path(__file__).with_name("metrics.yaml")
DEFAULT_AS_OF = date(2025, 12, 31)
DEFAULT_PERIOD_DAYS = 90
MAX_LIMIT = 500


class MetricError(ValueError):
    """Raised for invalid requests. Messages are written to help an LLM self-correct."""


@dataclass
class MetricResult:
    metric: str
    kind: str
    rows: list[dict[str, Any]]
    sql: str
    params: list[Any]
    as_of: str
    period: tuple[str, str] | None
    description: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def value(self) -> float | None:
        """Scalar value when no dimensions were requested."""
        return self.rows[0]["value"] if len(self.rows) == 1 and len(self.rows[0]) == 1 else None


def _date(s: str | date | None, default: date) -> date:
    if s is None:
        return default
    if isinstance(s, date):
        return s
    try:
        return date.fromisoformat(s)
    except ValueError as e:
        raise MetricError(f"Invalid date {s!r}; use YYYY-MM-DD.") from e


class MetricStore:
    def __init__(self, data_dir: str | Path = "data", yaml_path: str | Path = DEFAULT_YAML, con=None):
        spec = yaml.safe_load(Path(yaml_path).read_text())
        self.sources: dict = spec["sources"]
        self.metrics: dict = spec["metrics"]
        self.con = con or connect(data_dir)

    # ---------- catalog (what the LLM is allowed to see / choose) ----------
    def dimensions_for(self, metric: str) -> list[str]:
        m = self._metric(metric)
        src = m["source"] if m["kind"] != "ratio" else self._metric(m["numerator"])["source"]
        return list(self.sources[src]["dimensions"])

    def catalog(self, domain: str | None = None) -> list[dict]:
        return [{"metric": k, "domain": v["domain"], "kind": v["kind"], "description": v["description"],
                 "synonyms": v.get("synonyms", []), "dimensions": self.dimensions_for(k)}
                for k, v in self.metrics.items() if domain is None or v["domain"] == domain]

    # ---------- query ----------
    def query(self, metric: str, dimensions: list[str] | None = None, filters: dict[str, Any] | None = None,
              as_of: str | None = None, period: tuple[str, str] | list[str] | None = None,
              limit: int = 100, access_levels: set[str] | None = None) -> MetricResult:
        """access_levels: row-level security for sources that declare `access_column`.
        None = unrestricted (internal/batch use); tools always pass the caller's levels."""
        m = self._metric(metric)
        dims = list(dimensions or [])
        filters = dict(filters or {})
        as_of_d = _date(as_of, DEFAULT_AS_OF)
        if period:
            if len(period) != 2:
                raise MetricError("period must be [start, end].")
            start, end = _date(period[0], as_of_d), _date(period[1], as_of_d)
        else:
            start, end = as_of_d - timedelta(days=DEFAULT_PERIOD_DAYS - 1), as_of_d
        if start > end:
            raise MetricError("period start is after period end.")
        limit = max(1, min(int(limit), MAX_LIMIT))

        if m["kind"] == "ratio":
            return self._ratio(metric, m, dims, filters, as_of_d, start, end, limit, access_levels)
        sql, params = self._compile(m, dims, filters, as_of_d, start, end, limit, access_levels)
        rows = self._run(sql, params, dims)
        return MetricResult(metric, m["kind"], rows, sql, params, as_of_d.isoformat(),
                            (start.isoformat(), end.isoformat()) if m["kind"] == "flow" else None,
                            m["description"])

    # ---------- internals ----------
    def _metric(self, name: str) -> dict:
        if name not in self.metrics:
            raise MetricError(f"Unknown metric {name!r}. Available: {', '.join(self.metrics)}.")
        return self.metrics[name]

    @staticmethod
    def _render(tmpl: str, as_of: date, start: date, end: date) -> str:
        # Dates are validated date objects, so literal rendering is injection-safe.
        return (tmpl.replace("{as_of}", f"DATE '{as_of}'")
                    .replace("{start}", f"DATE '{start}'").replace("{end}", f"DATE '{end}'"))

    def _compile(self, m: dict, dims, filters, as_of, start, end, limit, access_levels=None):
        src = self.sources[m["source"]]
        allowed = src["dimensions"]
        for d in list(dims) + list(filters):
            if d not in allowed:
                raise MetricError(f"Dimension {d!r} is not available for this metric. Allowed: {', '.join(allowed)}.")
        r = lambda s: self._render(s, as_of, start, end)  # noqa: E731
        select = [f"{r(allowed[d])} AS {d}" for d in dims] + [f"{r(m['expr'])} AS value"]
        where, params = [f"({r(m['where'])})"], []
        for d, v in filters.items():
            vals = v if isinstance(v, (list, tuple)) else [v]
            if not vals:
                raise MetricError(f"Empty filter for {d!r}.")
            where.append(f"{r(allowed[d])} IN ({', '.join('?' for _ in vals)})")
            params.extend(vals)
        if src.get("access_column") and access_levels is not None:
            levels = sorted(access_levels) or ["__none__"]
            where.append(f"{src['access_column']} IN ({', '.join('?' for _ in levels)})")
            params.extend(levels)
        sql = f"SELECT {', '.join(select)}\nFROM {src['table']}\nWHERE {' AND '.join(where)}"
        if dims:
            sql += f"\nGROUP BY {', '.join(str(i + 1) for i in range(len(dims)))}"
            sql += f"\nORDER BY value DESC NULLS LAST\nLIMIT {limit}"
        return sql, params

    def _run(self, sql: str, params: list, dims: list[str]) -> list[dict]:
        # One cursor per query: a DuckDB connection must not be shared across threads
        # (found by the parallel e2e eval: wrong figures + 'connection is busy' errors).
        cur = self.con.cursor()
        cur.execute(sql, params)
        cols = [c[0] for c in cur.description]
        rows = []
        for rec in cur.fetchall():
            row = dict(zip(cols, rec))
            v = row["value"]
            row["value"] = round(float(v), 2) if v is not None else (0.0 if not dims else None)
            rows.append(row)
        if not rows and not dims:
            rows = [{"value": 0.0}]
        return rows

    def _ratio(self, name, m, dims, filters, as_of, start, end, limit, access_levels=None) -> MetricResult:
        days = (end - start).days + 1
        num = self.query(m["numerator"], dims, filters, as_of.isoformat(), (start.isoformat(), end.isoformat()), MAX_LIMIT, access_levels)
        den = self.query(m["denominator"], dims, filters, as_of.isoformat(), (start.isoformat(), end.isoformat()),
                         MAX_LIMIT, access_levels)
        key = lambda row: tuple(row[d] for d in dims)  # noqa: E731
        den_map = {key(x): x["value"] for x in den.rows}
        rows = []
        for x in num.rows:
            d = den_map.get(key(x))
            v = round(x["value"] / d * days, 1) if d else None
            rows.append({**{k: x[k] for k in dims}, "value": v})
        rows.sort(key=lambda x: (x["value"] is None, -(x["value"] or 0)))
        return MetricResult(name, "ratio", rows[:limit], f"-- numerator\n{num.sql}\n-- denominator\n{den.sql}",
                            num.params + den.params, as_of.isoformat(), (start.isoformat(), end.isoformat()),
                            m["description"], meta={"days": days, "numerator": num.rows, "denominator": den.rows})
