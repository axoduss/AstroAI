"""Repro: resume of a session paused at an HITL gate counts historical errors."""
from __future__ import annotations
import os, sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
os.chdir(project_root)
os.environ["MAX_CONSECUTIVE_SAME_TOOL"] = "3"

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from muphrid.graph.nodes import StuckLoopError, _check_stuck_loop


def _ai(tool_name, args, call_id):
    return AIMessage(content="", tool_calls=[
        {"name": tool_name, "args": args, "id": call_id, "type": "tool_call"}])


def _err_tool(name, cid, content):
    return ToolMessage(content=content, name=name, tool_call_id=cid, status="error")


# Checkpoint state of the real M31 session: 3 failed noise_reduction calls
# ("unknown algorithm 'NL-Bayes'"), then the agent presented variants and the
# graph interrupted at the HITL gate. Note: the LAST HumanMessage ("old
# session") is BEFORE the errors — no HumanMessage or advance_phase after
# them, because the gate is a review, not a new phase.
checkpoint = [
    HumanMessage(content="old session start"),
    _ai("noise_reduction", {"algorithm": "NL-Bayes"}, "e1"),
    _err_tool("noise_reduction", "e1", "siril denoise: unknown algorithm 'NL-Bayes'"),
    _ai("noise_reduction", {"algorithm": "NL-Bayes"}, "e2"),
    _err_tool("noise_reduction", "e2", "siril denoise: unknown algorithm 'NL-Bayes'"),
    _ai("noise_reduction", {"algorithm": "NL-Bayes"}, "e3"),
    _err_tool("noise_reduction", "e3", "siril denoise: unknown algorithm 'NL-Bayes'"),
    AIMessage(content="Here are the variants I produced for review."),
]

try:
    _check_stuck_loop(list(checkpoint), {})
    print("ok    checkpoint alone does not trip")
except StuckLoopError as e:
    print("FAIL  checkpoint alone trips:", str(e)[:150])
    sys.exit(1)

# resume_session / approve_variant_action call graph.astream(Command(resume=...)).
# While the gate was open, hitl_check's earlier passes had already injected
# HITL HumanMessages into the transcript — after the errors but these are
# system-injected review prompts, exactly what the persisted transcript shows.
# On resume the agent re-runs agent_node over the SAME state; before it makes
# any new call, _check_stuck_loop sees the full transcript with no NEW
# boundary after the 3 old errors.
resumed = list(checkpoint)
try:
    _check_stuck_loop(resumed, {})
    print("ok    resume with no new calls does not trip")
except StuckLoopError as e:
    print("BUG   resume without any new call trips immediately:", str(e)[:200])
    sys.exit(2)

# Positive control: 3 fresh failures in the CURRENT tick (no concluding text
# after the last failing ToolMessage — the check runs at the start of the
# next tick) must still abort.
fresh = list(checkpoint) + [
    _ai("noise_reduction", {"algorithm": "standard"}, "f1"),
    _err_tool("noise_reduction", "f1", "siril denoise: input file missing"),
    _ai("noise_reduction", {"algorithm": "standard"}, "f2"),
    _err_tool("noise_reduction", "f2", "siril denoise: input file missing"),
    _ai("noise_reduction", {"algorithm": "standard"}, "f3"),
    _err_tool("noise_reduction", "f3", "siril denoise: input file missing"),
]
try:
    _check_stuck_loop(fresh, {})
    print("FAIL  3 fresh consecutive failures must still abort")
    sys.exit(3)
except StuckLoopError:
    print("ok    3 fresh consecutive failures still abort")
