"""Pluggable LLM backends.

The workflow only needs two capabilities: JSON output (classification and tool
planning) and plain text (answer composition). Tool *execution* is done by
deterministic graph nodes, so no vendor-specific tool-calling API is needed.

Backends:
  ClaudeCLI   shells out to the Claude Code CLI in headless mode (`claude -p`),
              using your local Claude login. No API key in this repo.
  FakeLLM     scripted responses for tests / CI.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from typing import Protocol

from finance_agent import tracing


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    def text(self, system: str, prompt: str, *, purpose: str) -> str: ...
    def json(self, system: str, prompt: str, *, purpose: str) -> dict: ...


def parse_json(s: str) -> dict:
    """Extract the first JSON object from model output (tolerates ```json fences)."""
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        raise LLMError(f"No JSON object in model output: {s[:200]!r}")
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError as e:
        raise LLMError(f"Invalid JSON from model: {e}: {s[:200]!r}") from e


def _generation(purpose: str, system: str, prompt: str):
    """Open a generation observation under the current graph node (if tracing)."""
    parent = tracing.current()
    if not parent:
        return None
    return parent.child(purpose, as_type="generation", input=prompt,
                        metadata={"prompt_name": purpose,
                                  "prompt_version": hashlib.sha1(system.encode()).hexdigest()[:8]})


class ClaudeCLI:
    """Calls `claude -p` with built-in tools disabled, in an empty temp directory."""

    def __init__(self, model: str | None = None, cli: str | None = None, timeout: int = 120):
        default = os.path.expanduser("~/.local/bin/claude")  # native installer location
        self.cli = (cli or os.environ.get("CLAUDE_CLI") or shutil.which("claude")
                    or (default if os.path.exists(default) else None))
        if not self.cli:
            raise LLMError("Claude CLI not found. Install Claude Code and run `claude` once to log in, "
                           "or set CLAUDE_CLI=/path/to/claude.")
        self.model = model or os.environ.get("FINANCE_AGENT_MODEL")  # None -> CLI default
        self.timeout = timeout
        self.calls: list[dict] = []   # minimal trace: purpose, latency, cost if reported

    def _run(self, system: str, prompt: str, purpose: str) -> str:
        gen = _generation(purpose, system, prompt)
        try:
            text, meta = self._call(system, prompt, purpose)
        except LLMError as e:
            if gen:
                gen.end(level="ERROR", status_message=str(e)[:300])
            raise
        if gen:
            u = meta.get("usage") or {}
            gen.end(output=text, model=meta.get("model"),
                    usage_details={k: int(u[k]) for k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                                                          "cache_creation_input_tokens") if u.get(k) is not None},
                    cost_details={"total": meta["cost_usd"]} if meta.get("cost_usd") else None)
        return text

    def _call(self, system: str, prompt: str, purpose: str) -> tuple[str, dict]:
        # No built-in tools, no MCP servers, no saved session: a pure completion call.
        cmd = [self.cli, "-p", "--output-format", "json", "--system-prompt", system, "--tools", "",
               "--strict-mcp-config", "--no-session-persistence"]
        if self.model:
            cmd += ["--model", self.model]
        with tempfile.TemporaryDirectory() as cwd:  # nothing on disk for the CLI to see
            try:
                p = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                                   timeout=self.timeout, cwd=cwd)
            except subprocess.TimeoutExpired as e:
                raise LLMError(f"Claude CLI timed out ({purpose}).") from e
        if p.returncode != 0:
            raise LLMError(f"Claude CLI failed ({purpose}): {p.stderr.strip()[:300]}")
        out = json.loads(p.stdout)
        if out.get("is_error") or out.get("terminal_reason") == "api_error":
            raise LLMError(f"Claude CLI error ({purpose}): {str(out.get('result', ''))[:300] or 'api_error'} "
                           "(not logged in? run `claude` once and sign in)")
        meta = {"purpose": purpose, "duration_ms": out.get("duration_ms"), "cost_usd": out.get("total_cost_usd"),
                "usage": out.get("usage"), "model": next(iter(out.get("modelUsage") or {}), self.model)}
        self.calls.append(meta)
        return out.get("result", ""), meta

    def text(self, system: str, prompt: str, *, purpose: str) -> str:
        return self._run(system, prompt, purpose)

    def json(self, system: str, prompt: str, *, purpose: str) -> dict:
        sys2 = system + "\n\nRespond with a single JSON object only. No prose, no code fences."
        return parse_json(self._run(sys2, prompt, purpose))


class FakeLLM:
    """Scripted LLM: `script[purpose]` is a list of responses consumed in order
    (dicts for json(), strings for text()). Records every prompt for assertions."""

    def __init__(self, script: dict[str, list]):
        self.script = {k: list(v) for k, v in script.items()}
        self.prompts: list[tuple[str, str]] = []
        self.calls: list[dict] = []

    def _next(self, purpose: str, prompt: str):
        self.prompts.append((purpose, prompt))
        self.calls.append({"purpose": purpose})
        if not self.script.get(purpose):
            raise LLMError(f"FakeLLM has no scripted response left for {purpose!r}")
        out = self.script[purpose].pop(0)
        gen = _generation(purpose, purpose, prompt)
        if gen:
            gen.end(output=out, model="fake")
        return out

    def text(self, system: str, prompt: str, *, purpose: str) -> str:
        return self._next(purpose, prompt)

    def json(self, system: str, prompt: str, *, purpose: str) -> dict:
        return self._next(purpose, prompt)
