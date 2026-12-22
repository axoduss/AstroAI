"""End-to-end repro of the resume bug: real graph, real checkpointer.

Flow:
1. Build the graph with a fake model that first makes 3 noise_reduction
   calls that all fail (like the M31 run), then calls present_for_review
   → HITL gate → interrupt.
2. Persist the checkpoint (SqliteSaver, in-memory sqlite).
3. Resume with Command(resume=approval_resume_event(...)) — exactly what
   approve_variant_action does — with a model that calls NO tool this time.
4. Assert: the resume must NOT abort with StuckLoopError before any new
   call is made.
"""
from __future__ import annotations
import os, sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
os.chdir(project_root)
os.environ["MAX_CONSECUTIVE_SAME_TOOL"] = "3"

import json
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from muphrid.graph import review as review_ctl
from muphrid.graph import hitl as hitl_mod
from muphrid.graph.graph import build_graph

SCRIPT_TAG = "__RESUME_REPRO__"

# ── Fake model driven by a script of responses ─────────────────────────────
calls = []

def make_scripted_model(responses):
    class FakeModel:
        def bind_tools(self, tools):
            return self
        async def ainvoke(self, messages, config=None, **kw):
            idx = calls[0] if calls else 0
            r = responses[min(len(responses) - 1, len(calls))]
            calls.append(1)
            return r
        def invoke(self, messages, config=None, **kw):
            r = responses[min(len(responses) - 1, len(calls))]
            calls.append(1)
            return r
    return FakeModel()

def ai_tools(*specs):
    return AIMessage(content="", tool_calls=[
        {"name": n, "args": a, "id": i, "type": "tool_call"} for n, a, i in specs])

import tempfile
fake_path = Path(tempfile.mkdtemp(prefix="repro_")) / "img.fit"
fake_path.write_bytes(b"SIMPLE  = T\nEND\n")

fail_tool = ToolMessage(
    content="siril denoise: unknown algorithm 'NL-Bayes'",
    name="noise_reduction", tool_call_id="e1", status="error")

# Script: 3 fails + present + (after resume) analyze text only, no tool call.
from muphrid.graph.state import ProcessingPhase
stage = {"n": 0}
class Scripted:
    def bind_tools(self, tools):
        return self
    def invoke(self, messages, config=None, **kw):
        n = stage["n"]
        stage["n"] += 1
        if n < 3:
            return ai_tools(("noise_reduction", {"algorithm": "NL-Bayes"}, f"e{n+1}"))
        if n == 3:
            # hitl_check pass 1 already ran; present then text to reach gate
            return ai_tools(("present_for_review", {"mode": "add"}, "pr1"))
        if n == 4:
            return AIMessage(content="Here are the variants for review.")
        # after resume: no new tool call — just narrate
        return AIMessage(content="Resumed. Continuing analysis.")

def fake_action_node(state):
    # Minimal action: produce ToolMessages for the last AIMessage's calls.
    last = state["messages"][-1]
    outs = []
    for tc in last.tool_calls:
        if tc["name"] == "noise_reduction":
            outs.append(ToolMessage(
                content="siril denoise: unknown algorithm 'NL-Bayes'",
                name="noise_reduction", tool_call_id=tc["id"], status="error"))
        else:
            outs.append(ToolMessage(
                content=json.dumps({"presented": []}),
                name=tc["name"], tool_call_id=tc["id"]))
    return {"messages": outs}

import muphrid.graph.graph as graph_mod
import muphrid.graph.nodes as nodes_mod

# Patch model factory + action node at module level before build.
_orig_build = graph_mod.build_graph
def patched_build(checkpointer=None, base_model=None):
    from langgraph.graph import END, StateGraph
    from muphrid.graph.nodes import (
        agent_chat, auto_checkpoint, hitl_check, make_agent_node,
        phase_router, route_after_agent, route_after_phase_router,
        variant_snapshot,
    )
    from muphrid.graph.state import AstroState

    model_factory = lambda phase: Scripted()
    agent_node = make_agent_node(model_factory)
    builder = StateGraph(AstroState)
    builder.add_node("phase_router", phase_router)
    builder.add_node("agent", agent_node)
    builder.add_node("auto_checkpoint", auto_checkpoint)
    builder.add_node("action", fake_action_node)
    builder.add_node("variant_snapshot", variant_snapshot)
    builder.add_node("hitl_check", hitl_check)
    builder.add_node("agent_chat", agent_chat)
    builder.set_entry_point("phase_router")
    builder.add_conditional_edges("agent", route_after_agent, {
        "action": "auto_checkpoint", "hitl_check": "hitl_check",
        "agent_chat": "agent_chat", "__end__": END})
    builder.add_edge("auto_checkpoint", "action")
    builder.add_edge("action", "variant_snapshot")
    builder.add_edge("variant_snapshot", "hitl_check")
    builder.add_edge("hitl_check", "agent")
    builder.add_edge("agent_chat", "agent")
    builder.add_conditional_edges("phase_router", route_after_phase_router,
                                  {"agent": "agent", "__end__": END})
    return builder.compile(checkpointer=checkpointer)

graph_mod.build_graph = patched_build

graph = patched_build(checkpointer=MemorySaver())
config = {"configurable": {"thread_id": "repro-m31"}}
hitl_mod.set_hitl_tool_enabled("present_for_review", True)
hitl_mod.set_hitl_tool_enabled("noise_reduction", True)

state_in = {
    "phase": ProcessingPhase.LINEAR,
    "dataset": {"working_dir": str(fake_path.parent)},
    "paths": {"current_image": str(fake_path)},
    "metadata": {}, "metrics": {"is_linear_estimate": False},
    "messages": [], "active_hitl": False, "review_session": None,
    "variant_pool": [], "visual_context": [], "user_feedback": {},
    "history": [], "processing_report": [], "regression_warnings": [],
}

interrupt_payload = None
for chunk in graph.stream(state_in, config=config, stream_mode="updates"):
    if "__interrupt__" in chunk:
        interrupt_payload = chunk["__interrupt__"][0].value

print("interrupt reached:", interrupt_payload is not None)

# Resume exactly like approve_variant_action does.
resume = Command(resume=review_ctl.approval_resume_event("var1", "ok"))
try:
    chunks = list(graph.stream(resume, config=config, stream_mode="updates"))
    print("ok    resume completed without StuckLoopError; chunks:", len(chunks))
except Exception as e:
    print("BUG   resume aborted:", type(e).__name__, str(e)[:250])
    sys.exit(2)
