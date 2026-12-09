"""Framework-agnostic tool layer.

Each tool declares a JSON schema (usable directly as an Anthropic / OpenAI
tool definition or an MCP tool), validates its input, enforces the caller's
permissions, and returns a ToolResult with citations. Orchestrators
(LangGraph, Agent Framework, MCP server...) only call `registry.call()`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable

# Which metric domains each role may query (document access is handled by access_level).
ROLE_DOMAINS: dict[str, set[str]] = {
    "ap_officer": {"AP"},
    "ar_officer": {"AR"},
    "finance_manager": {"AP", "AR", "GL"},
    "cfo_office": {"AP", "AR", "GL"},
    "admin": {"AP", "AR", "GL"},
}


@dataclass(frozen=True)
class ToolContext:
    user_id: str
    role: str


@dataclass
class ToolResult:
    ok: bool
    content: dict[str, Any] = field(default_factory=dict)
    citations: list[str] = field(default_factory=list)
    error: str | None = None
    error_type: str | None = None   # "invalid_input" | "permission_denied" | "not_found"

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v not in (None, [], {})} | {"ok": self.ok}


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[[dict, ToolContext], ToolResult]

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


_TYPES = {"string": str, "integer": int, "array": list, "object": dict, "number": (int, float)}


def validate(schema: dict, args: dict) -> str | None:
    """Minimal JSON-schema check (required, types, enums, no unknown keys)."""
    props = schema.get("properties", {})
    for k in schema.get("required", []):
        if k not in args:
            return f"Missing required argument {k!r}."
    for k, v in args.items():
        if k not in props:
            return f"Unknown argument {k!r}. Allowed: {', '.join(props)}."
        p = props[k]
        if v is None:
            continue
        t = _TYPES.get(p.get("type"))
        if t and not isinstance(v, t):
            return f"Argument {k!r} must be of type {p['type']}."
        if "enum" in p and v not in p["enum"]:
            return f"Argument {k!r} must be one of {p['enum']}."
    return None


class ToolRegistry:
    def __init__(self):
        self.tools: dict[str, Tool] = {}

    def register(self, tool: Tool):
        self.tools[tool.name] = tool

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    def call(self, name: str, args: dict, ctx: ToolContext) -> ToolResult:
        if ctx.role not in ROLE_DOMAINS:
            return ToolResult(False, error=f"Unknown role {ctx.role!r}.", error_type="permission_denied")
        tool = self.tools.get(name)
        if not tool:
            return ToolResult(False, error=f"Unknown tool {name!r}. Available: {', '.join(self.tools)}.",
                              error_type="invalid_input")
        err = validate(tool.input_schema, args or {})
        if err:
            return ToolResult(False, error=err, error_type="invalid_input")
        return tool.fn(args or {}, ctx)
