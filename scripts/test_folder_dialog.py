"""Test for the native folder-picker helper + GUI wiring.

Runs headless: the dialog helper itself is tested with mocked tkinter,
the GUI wiring is checked by AST inspection (gradio not required).
"""
import ast
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

root = Path(__file__).resolve().parent.parent
helper = root / "scripts" / "folder_dialog.py"
src = (root / "muphrid" / "gradio_app.py").read_text()

fails = []

def check(name, cond):
    print(("OK  " if cond else "FAIL") + " " + name)
    if not cond:
        fails.append(name)

# 1. Syntax check of both files
ast.parse(src)
ast.parse(helper.read_text())
check("py_compile equivalent (AST parse) OK", True)

# 2. Helper behaviour: chosen path -> stdout, cancel -> empty
fake = types.ModuleType("tkinter")
fake_tk_instance = mock.MagicMock()
fake_tk = types.ModuleType("tkinter")
fake_tk.Tk = mock.MagicMock(return_value=fake_tk_instance)
fake_filedialog = types.ModuleType("tkinter.filedialog")

def _run_helper(chosen):
    fake_filedialog.askdirectory = mock.MagicMock(return_value=chosen)
    with mock.patch.dict(sys.modules, {"tkinter": fake_tk, "tkinter.filedialog": fake_filedialog}):
        ns = {"__name__": "__main__"}
        exec(compile(helper.read_text(), str(helper), "exec"), ns)

# chosen path
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    _run_helper("/data/m42")
out = buf.getvalue()
check(f"chosen path -> stdout ('{out.strip()}')", out.strip() == "/data/m42")
# topmost attribute set on the hidden root window
check("topmost attribute set", fake_tk_instance.attributes.called and
      mock.call("-topmost", True) in fake_tk_instance.attributes.call_args_list)
# cancel
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    _run_helper("")
check("cancel -> empty stdout", buf.getvalue() == "")

# 3. GUI wiring in gradio_app.py
check("'Sfoglia' button exists", "Sfoglia" in src)
check("handler _browse_dataset_folder defined", "def _browse_dataset_folder" in src)
check("subprocess.run used (separate process)", "subprocess.run" in src)
check("button click wired to textbox output", "browse_btn.click" in src and
      "outputs=[dataset_path]" in src)
check("cancel keeps current value (gr.update())", "return gr.update()" in src)
check("helper path points to scripts/folder_dialog.py", "folder_dialog.py" in src)

print()
if fails:
    print("FAILED:", ", ".join(fails))
    sys.exit(1)
print("ALL CHECKS PASSED")
