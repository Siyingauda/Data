"""Tracing: one trace per question, with nested observations for graph nodes,
LLM generations and tool calls, plus scores (grounding, status, eval results,
user feedback).

Backends (chosen by `get_tracer()`):
  LangfuseTracer  if LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are set (self-hosted Langfuse via docker)
  JsonlTracer     if FINANCE_AGENT_TRACE_DIR is set (offline: one JSON line per observation)
  NullTracer      otherwise (tests)

The current observation is held in a context variable, so LLM and tool calls
made inside a graph node attach to that node without passing handles around.
"""
from __future__ import annotations

import contextvars
import json
import os
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

_current: contextvars.ContextVar["Obs | None"] = contextvars.ContextVar("current_obs", default=None)


def current() -> "Obs | None":
    return _current.get()


class Obs:
    """A trace or observation handle (backend-neutral)."""

    def __init__(self, tracer: "Tracer", trace_id: str, obs_id: str, raw: Any = None):
        self.tracer, self.trace_id, self.id, self.raw = tracer, trace_id, obs_id, raw

    def child(self, name: str, as_type: str = "span", **kw) -> "Obs":
        return self.tracer._start(self, name, as_type, **kw)

    def end(self, **kw) -> None:
        self.tracer._end(self, **kw)

    @contextmanager
    def activate(self) -> Iterator["Obs"]:
        tok = _current.set(self)
        try:
            yield self
        finally:
            _current.reset(tok)


class Tracer:
    enabled = False

    def start_trace(self, name: str, *, input: Any, user_id: str, session_id: str,
                    tags: list[str] | None = None, metadata: dict | None = None) -> Obs:
        return Obs(self, uuid.uuid4().hex, uuid.uuid4().hex)

    def _start(self, parent: Obs, name: str, as_type: str, **kw) -> Obs:
        return Obs(self, parent.trace_id, uuid.uuid4().hex)

    def _end(self, obs: Obs, **kw) -> None:
        pass

    def score(self, trace_id: str, name: str, value: float | str, *, data_type: str | None = None,
              comment: str | None = None) -> None:
        pass

    def flush(self) -> None:
        pass

    def trace_url(self, trace_id: str) -> str | None:
        return None


NullTracer = Tracer


class JsonlTracer(Tracer):
    enabled = True

    def __init__(self, out_dir: str | Path):
        self.path = Path(out_dir) / f"traces-{datetime.now(timezone.utc):%Y%m%d}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._t0: dict[str, float] = {}

    def _write(self, rec: dict) -> None:
        rec["ts"] = datetime.now(timezone.utc).isoformat()
        with self.path.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def start_trace(self, name, *, input, user_id, session_id, tags=None, metadata=None) -> Obs:
        o = super().start_trace(name, input=input, user_id=user_id, session_id=session_id)
        self._t0[o.id] = time.perf_counter()
        self._write({"event": "trace_start", "trace_id": o.trace_id, "id": o.id, "name": name, "input": input,
                     "user_id": user_id, "session_id": session_id, "tags": tags, "metadata": metadata})
        return o

    def _start(self, parent, name, as_type, **kw) -> Obs:
        o = Obs(self, parent.trace_id, uuid.uuid4().hex)
        self._t0[o.id] = time.perf_counter()
        self._write({"event": "start", "trace_id": o.trace_id, "id": o.id, "parent": parent.id,
                     "name": name, "type": as_type, **kw})
        return o

    def _end(self, obs, **kw) -> None:
        ms = round((time.perf_counter() - self._t0.pop(obs.id, time.perf_counter())) * 1000, 1)
        self._write({"event": "end", "trace_id": obs.trace_id, "id": obs.id, "ms": ms, **kw})

    def score(self, trace_id, name, value, *, data_type=None, comment=None) -> None:
        self._write({"event": "score", "trace_id": trace_id, "name": name, "value": value, "comment": comment})


class LangfuseTracer(Tracer):
    enabled = True

    def __init__(self):
        from langfuse import Langfuse, propagate_attributes
        self.lf = Langfuse()
        self._propagate = propagate_attributes
        self.host = os.environ.get("LANGFUSE_HOST", "http://localhost:3000").rstrip("/")

    def start_trace(self, name, *, input, user_id, session_id, tags=None, metadata=None) -> Obs:
        with self._propagate(user_id=user_id, session_id=session_id, tags=tags or [], trace_name=name,
                             metadata={k: str(v) for k, v in (metadata or {}).items()}):
            span = self.lf.start_observation(name=name, as_type="agent", input=input, metadata=metadata)
        return Obs(self, span.trace_id, span.id, span)

    def _start(self, parent, name, as_type, **kw) -> Obs:
        span = parent.raw.start_observation(name=name, as_type=as_type, **kw)
        return Obs(self, parent.trace_id, span.id, span)

    def _end(self, obs, **kw) -> None:
        if kw:
            obs.raw.update(**kw)
        obs.raw.end()

    def score(self, trace_id, name, value, *, data_type=None, comment=None) -> None:
        self.lf.create_score(trace_id=trace_id, name=name, value=value, data_type=data_type, comment=comment)

    def flush(self) -> None:
        self.lf.flush()

    def trace_url(self, trace_id: str) -> str | None:
        try:
            return self.lf.get_trace_url(trace_id=trace_id)
        except Exception:  # noqa: BLE001
            return None


def get_tracer() -> Tracer:
    if os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
        return LangfuseTracer()
    if os.environ.get("FINANCE_AGENT_TRACE_DIR"):
        return JsonlTracer(os.environ["FINANCE_AGENT_TRACE_DIR"])
    return NullTracer()


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal .env loader (no extra dependency). Existing env vars win."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            if v.strip():
                os.environ.setdefault(k.strip(), v.strip())
