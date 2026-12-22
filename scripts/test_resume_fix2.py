"""Tests for the resume/HITL fix: proposal recovery at resumed gates."""
from __future__ import annotations
import json, os, sys, tempfile
from pathlib import Path

project_root = Path('/workspace/repo_fix2/AstroAI-main')
sys.path.insert(0, str(project_root))
os.chdir(project_root)

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from muphrid.graph import hitl as hitl_mod
from muphrid.graph import nodes
from muphrid.graph import review as review_ctl
from muphrid.graph.state import ProcessingPhase

_failures = []
def check(name, ok, detail=""):
    print(("ok  " if ok else "FAIL") + " " + name + ((" - " + detail) if detail else ""))
    if not ok: _failures.append(name)

def temp_fit(name="variant.fit"):
    p = Path(tempfile.mkdtemp(prefix="fix2_")) / name
    p.write_bytes(b"SIMPLE =                    T\nEND\n")
    return str(p)

def make_variant(vid):
    return {
        "id": vid, "phase": "stretch", "tool_name": "stretch_image",
        "label": vid + " label", "params": {}, "file_path": temp_fit(vid + ".fit"),
        "preview_path": None, "metrics": {}, "created_at": review_ctl.utc_now(), "rationale": None,
    }

def base_state():
    return {
        "phase": ProcessingPhase.STRETCH,
        "dataset": {"working_dir": tempfile.mkdtemp(prefix="fix2_wd_")},
        "paths": {"current_image": None}, "metadata": {},
        "metrics": {"is_linear_estimate": False}, "messages": [],
        "active_hitl": False, "review_session": None, "variant_pool": [],
        "visual_context": [], "user_feedback": {},
    }

# 1. ensure_proposal_covers_pool rebuilds an empty proposal
session = review_ctl.make_review_session(
    state=base_state(), hitl_key="stretch_image", tool_name="stretch_image",
    status="awaiting_human_approval",
)
pool = [make_variant("v1"), make_variant("v2")]
recovered = review_ctl.ensure_proposal_covers_pool(session, pool)
check("ensure_proposal_covers_pool rebuilds empty proposal", recovered is not None)
ids = review_ctl.proposal_candidate_ids(recovered)
check("recovered proposal covers pool ids", ids == {"v1", "v2"}, str(ids))
check("ensure_proposal_covers_pool is idempotent",
      review_ctl.ensure_proposal_covers_pool(recovered, pool) is None)
check("ensure_proposal_covers_pool keeps valid presented candidate",
      review_ctl.ensure_proposal_covers_pool(
          review_ctl.update_review_session(
              session, proposal=review_ctl.proposal_from_candidates(
                  [{"variant_id": "v1", "rationale": "presented"}])),
          pool) is None)
check("ensure_proposal_covers_pool rebuilds fully stale proposal",
      review_ctl.proposal_candidate_ids(
          review_ctl.ensure_proposal_covers_pool(
              review_ctl.update_review_session(
                  session, proposal=review_ctl.proposal_from_candidates(
                      [{"variant_id": "gone", "rationale": "stale"}])),
              pool)) == {"v1", "v2"})
check("ensure_proposal_covers_pool no-op with existing candidates",
      review_ctl.ensure_proposal_covers_pool(session, []) is None)
check("ensure_proposal_covers_pool no-op when closed",
      review_ctl.ensure_proposal_covers_pool({"status": "closed"}, pool) is None)

# 2. hitl_check with resumed gate (open session, empty proposal, tool already
#    analyzed) recovers candidates from pool instead of routing to curation.
hitl_mod.set_hitl_tool_enabled("stretch_image", True)
import muphrid.graph.nodes as nodes_mod
from langgraph.types import interrupt as real_interrupt

captured = {}
def fake_interrupt(payload):
    captured["payload"] = payload
    return review_ctl.approval_resume_event("stretch_image_v1", "looks good")
nodes_mod.interrupt = fake_interrupt
state = base_state()
variant = make_variant("stretch_image_v1")
state["active_hitl"] = True
state["variant_pool"] = [variant]
state["review_session"] = review_ctl.make_review_session(
    state=state, hitl_key="stretch_image", tool_name="stretch_image",
    status="awaiting_human_approval",
)
state["messages"] = [
    HumanMessage(content="analyze"),
    ToolMessage(content=json.dumps({"output_path": variant["file_path"]}),
                name="stretch_image", tool_call_id="t1"),
    AIMessage(content="Here is my analysis of the stretched result."),
]
update = nodes.hitl_check(state)
# curation_update would return a messages update routing to the agent;
# the fix should instead fall through and produce a review payload.
check("hitl_check recovers proposal at resumed gate instead of curation loop",
      not any("HITL CURATION" in str(m.content) for m in update.get("messages", [])),
      str(update.get("messages", []))[:200])

# Simulate the interrupt via monkeypatched interrupt()
update = nodes.hitl_check(state)
check("approval closes gate", update.get("active_hitl") is False)
check("review_session closed after approval",
      (update.get("review_session") or {}).get("status") == "closed")
check("variant promoted", "HUMAN APPROVED" in update["messages"][0].content)

# 3. Approval of pool variant not in proposal is still accepted (fix of
#    silent rejection) — use a session whose proposal lacks the variant.
state2 = base_state()
v2 = make_variant("stretch_image_v2")
state2["active_hitl"] = True
state2["variant_pool"] = [v2]
state2["review_session"] = review_ctl.make_review_session(
    state=state2, hitl_key="stretch_image", tool_name="stretch_image",
    status="awaiting_human_approval",
)
state2["messages"] = [
    HumanMessage(content="go"),
    ToolMessage(content=json.dumps({"output_path": v2["file_path"]}),
                name="stretch_image", tool_call_id="t2"),
    AIMessage(content="analysis"),
]
def fake_interrupt2(payload):
    return review_ctl.approval_resume_event("stretch_image_v2")
nodes_mod.interrupt = fake_interrupt2
update2 = nodes.hitl_check(state2)
check("pool-variant approval accepted after recovery",
      update2.get("active_hitl") is False
      and (update2.get("review_session") or {}).get("status") == "closed",
      str(update2.get("review_session"))[:120])

# 4. Empty-text feedback at a gate is routed as feedback, not approval
def fake_interrupt3(payload):
    return {"type": "feedback", "text": ""}
nodes_mod.interrupt = fake_interrupt3
state3 = dict(state2)
state3["review_session"] = review_ctl.make_review_session(
    state=state2, hitl_key="stretch_image", tool_name="stretch_image",
    status="awaiting_human_approval",
)
update3 = nodes.hitl_check(state3)
check("empty-text feedback stays in review (gate open)",
      update3.get("active_hitl") is True
      and review_ctl.review_is_open(update3.get("review_session")))

# restore
nodes_mod.interrupt = real_interrupt

print()
if _failures:
    print(str(len(_failures)) + " failure(s)")
    sys.exit(1)
print("All resume-fix tests passed.")
