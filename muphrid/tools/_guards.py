"""
_guards — shared defensive validation for tools that read paths from state.

Problem this solves (issue: plate_solve StuckLoopError on ollama/gemma):
tools read `state["paths"]["current_image"]`, which is None on a fresh run
(it is only populated after siril_stack). `Path(None)` then raises an opaque
    "argument should be a str or an os.PathLike object ... not 'NoneType'"
TypeError. The stuck-loop detector sees an error and lets the agent retry;
the agent gets no actionable information, calls the tool 3 times and the
run dies with StuckLoopError.

The contract here: a tool that cannot proceed because a state path is
missing returns a *structured ToolMessage error* (a Command the tool returns
directly), never a raw exception on a None path. The error text tells the
agent exactly which tool to call first (mirroring the existing pattern in
analyze_image, which already handled this correctly).
"""
from __future__ import annotations

from pathlib import Path

from langgraph.types import Command


def _error_command(tool_call_id, payload: dict, tool_name: str | None = None) -> Command:
    from muphrid.tools._toolmsg import make_tool_msg
    name = tool_name or "tool"
    return Command(update={
        "messages": [make_tool_msg(name, tool_call_id, payload)],
    })


def current_image_or_error(
    state: dict,
    tool_call_id: str | None,
    tool_name: str | None = None,
    *,
    prerequisite: str = "siril_stack",
    extra_hint: str | None = None,
) -> tuple[Path | None, Command | None]:
    """
    Read state.paths.current_image defensively.

    Returns (path, None) when a usable path is set, or (None, error_command)
    when it is missing/None — the caller returns the error_command immediately.

    `prerequisite` names the tool that populates current_image, so the agent
    knows what to run first instead of retrying blindly.
    """
    paths = (state or {}).get("paths") or {}
    image_path = paths.get("current_image")

    if not image_path or not str(image_path).strip():
        payload: dict = {
            "error": (
                "No image available: paths.current_image is not set in state, "
                f"so {prerequisite}-dependent processing cannot start."
            ),
            "cause": (
                "This tool works on the current stacked/processed image, which "
                "only exists after the preprocessing chain has run. On a fresh "
                "dataset current_image is null."
            ),
            "what_to_do": (
                f"Follow the phase pipeline: run ingest_dataset, build_masters, "
                f"calibrate_lights, register and then {prerequisite} first. "
                f"Do NOT retry this tool until {prerequisite} has completed — "
                f"retrying without an image will keep failing."
            ),
        }
        if extra_hint:
            payload["hint"] = extra_hint
        return None, _error_command(tool_call_id, payload, tool_name=tool_name)

    return Path(str(image_path)), None


def require_state_key_or_error(
    state: dict,
    tool_call_id: str | None,
    key_path: tuple[str, ...],
    tool_name: str | None = None,
    *,
    prerequisite: str,
    what: str,
) -> tuple[object, Command | None]:
    """
    Generic version for other state-sourced paths (dataset.working_dir,
    paths.masters.bias, ...). Returns (value, None) or (None, error_command).

    key_path is the lookup chain, e.g. ("dataset", "working_dir").
    """
    node = state or {}
    for key in key_path:
        if not isinstance(node, dict) or node.get(key) is None:
            dotted = ".".join(key_path)
            payload = {
                "error": f"Required state path '{dotted}' is not set; {what} cannot proceed.",
                "what_to_do": (
                    f"Run the prerequisite pipeline first ({prerequisite}); "
                    f"do not retry this tool until '{dotted}' is populated."
                ),
            }
            return None, _error_command(tool_call_id, payload, tool_name=tool_name)
        node = node[key]
    return node, None
