"""GUI smoke test with gradio stubbed out (headless env has no gradio).

Validates: module parses/loads up to the gradio import, resume_session
contains the pool-recovery fix, update_approval_controls enables controls
from a recovered proposal, and py_compile of the whole app.
"""
import ast, sys, types
from pathlib import Path

root = Path('/workspace/repo_fix2/AstroAI-main')
src = (root / 'muphrid' / 'gradio_app.py').read_text()

# 1. Syntax check
tree = ast.parse(src)
print('py_compile equivalent (AST parse) OK')

# 2. Fix markers present
assert 'approvable candidates from the variant pool' in src
assert 'recovered' in src
print('resume_session pool-recovery fix present: True')

# 3. Stub gradio and import the module for real
stub = types.ModuleType('gradio')
class _Skip:
    def __repr__(self):
        return 'skip'
def update(**kw):
    return {'__update__': kw}
def Warning(*a, **k):
    pass
class SelectData:
    pass
stub.gr = stub
stub.skip = _Skip()
stub.update = update
stub.Warning = Warning
stub.SelectData = SelectData
sys.modules['gradio'] = stub

sys.path.insert(0, str(root))
import os
os.chdir(root)
import muphrid.gradio_app as g

# 4. Approval controls enable from a recovered proposal (what the UI does
#    after resume when the pool is surfaced as candidates)
proposal = [{'variant': {'id': 'v1', 'label': 'test variant'},
             'rationale': '', 'presented_at': ''}]
dropdown, note, button = g.update_approval_controls(proposal, False)
assert dropdown.get('interactive') is True or dropdown['__update__'].get('interactive') is True
value = dropdown.get('value') or dropdown['__update__'].get('value')
assert value == 'v1'
assert button.get('interactive') is True or button['__update__'].get('interactive') is True
print('update_approval_controls enables with recovered proposal: True')

dropdown2, note2, button2 = g.update_approval_controls([], False)
assert dropdown2.get('interactive') is False or dropdown2['__update__'].get('interactive') is False
assert button2.get('interactive') is False or button2['__update__'].get('interactive') is False
print('update_approval_controls disabled with empty proposal: True')

# 5. resume_session has the HITL-gate re-render path
assert 'Session paused at an HITL gate' in src
assert '_proposal_from_review_session' in src
print('resume_session gate re-render path present: True')

print('GUI smoke test passed.')
