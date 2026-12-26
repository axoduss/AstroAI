"""
_toolmsg — factory for ToolMessage objects with `name` always populated.

Why this exists (issue: ToolMessage payloads reaching the model without
`name`): on some providers (notably ollama/gemma) a tool result whose
`name` is empty breaks the request or degrades tool-result grounding.
`_ensure_tool_message_identity` in graph/nodes.py repairs missing names as
a safety net before model.invoke(), but the correct fix is to never emit a
nameless ToolMessage in the first place.

Reference pattern: the `_tool_msg` helper in tools/utility/resolve_target.py.
Every tool should build its result/error ToolMessages through
`make_tool_msg(<tool_name>, ...)` instead of constructing ToolMessage
directly, so `name` is guaranteed non-empty by construction.
"""

from __future__ import annotations

import json

from langchain_core.messages import ToolMessage


def make_tool_msg(
    tool_name: str,
    tool_call_id: str | None,
    content,
    **kwargs,
) -> ToolMessage:
    """
    Build a ToolMessage with `name` always valorized.

    - `content`: a dict/list → serialized as indented JSON (default=str);
      a str → passed through as-is.
    - Any extra kwargs are forwarded to the ToolMessage constructor
      (e.g. `artifact`), except `name`, which is owned by `tool_name`.
    """
    if not isinstance(content, str):
        content = json.dumps(content, indent=2, default=str)
    return ToolMessage(
        content=content,
        tool_call_id=tool_call_id,
        name=tool_name,
        **kwargs,
    )
