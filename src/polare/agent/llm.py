"""Provider-neutral tool-use loop. Supports Anthropic (Claude) and OpenAI.

Pick the provider with LLM_PROVIDER=anthropic|openai in .env. Tools are defined once
in a neutral shape {name, description, parameters} and converted per provider.

run_tool_loop(...) returns the arguments of the `final_tool` call (a dict), or None
if the model never called it. Every other tool call is executed with `run_tool`.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Optional

MAX_TURNS = 6


# ---------------------------------------------------------------- config

def provider_name() -> str:
    return os.getenv("LLM_PROVIDER", "anthropic").strip().lower()


def model_name(provider: Optional[str] = None) -> str:
    p = provider or provider_name()
    if p == "openai":
        return os.getenv("OPENAI_MODEL", "")
    return os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5")


def is_configured(provider: Optional[str] = None) -> bool:
    p = provider or provider_name()
    key = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}.get(p)
    return bool(key and os.getenv(key) and model_name(p))


def make_client(provider: Optional[str] = None):
    p = provider or provider_name()
    if not is_configured(p):
        return None
    if p == "openai":
        import openai
        return openai.OpenAI()
    import anthropic
    return anthropic.Anthropic()


# ---------------------------------------------------------------- loops

ToolRunner = Callable[[str, dict], Any]


def run_tool_loop(provider: str, client, model: str, system: str, user: str, tools: list[dict],
                  run_tool: ToolRunner, final_tool: str) -> Optional[dict]:
    if provider == "openai":
        return _openai_loop(client, model, system, user, tools, run_tool, final_tool)
    return _anthropic_loop(client, model, system, user, tools, run_tool, final_tool)


def _safe_run(run_tool: ToolRunner, name: str, args: dict) -> str:
    try:
        return json.dumps(run_tool(name, args), default=str)
    except Exception as e:  # report tool errors back to the model
        return json.dumps({"error": str(e)})


def _anthropic_loop(client, model, system, user, tools, run_tool, final_tool):
    a_tools = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]
    messages: list[dict] = [{"role": "user", "content": user}]
    for _ in range(MAX_TURNS):
        resp = client.messages.create(model=model, max_tokens=2000, system=system, tools=a_tools, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for block in resp.content:
            if getattr(block, "type", None) != "tool_use":
                continue
            if block.name == final_tool:
                return dict(block.input)
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": _safe_run(run_tool, block.name, block.input)})
        if not results:
            return None
        messages.append({"role": "user", "content": results})
    return None


def _openai_loop(client, model, system, user, tools, run_tool, final_tool):
    o_tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                 "parameters": t["parameters"]}} for t in tools]
    messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for _ in range(MAX_TURNS):
        resp = client.chat.completions.create(model=model, messages=messages, tools=o_tools)
        msg = resp.choices[0].message
        calls = msg.tool_calls or []
        if not calls:
            return None
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                        for c in calls]})
        for c in calls:
            args = json.loads(c.function.arguments or "{}")
            if c.function.name == final_tool:
                return args
            messages.append({"role": "tool", "tool_call_id": c.id,
                             "content": _safe_run(run_tool, c.function.name, args)})
    return None
