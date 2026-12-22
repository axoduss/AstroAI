"""Test del fallback RAM nativo Windows (GlobalMemoryStatusEx via ctypes)."""
import sys, types, unittest
from unittest import mock
sys.path.insert(0, ".")

import os as _os
for _cand in (_os.path.expanduser("~/.local/lib/python3.11/site-packages"),
              "/workspace/.local/lib/python3.11/site-packages"):
    if _os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.append(_cand)


def _module_available(name):
    try:
        __import__(name)
        return True
    except Exception:
        return False


class _Any:
    def __getattr__(self, k):
        return _Any()

    def __call__(self, *a, **kw):
        return _Any()

    def __enter__(self):
        return _Any()

    def __exit__(self, *a):
        return False

    def __iter__(self):
        return iter([])


def _install_mock(name):
    if _module_available(name):
        return
    mod = types.ModuleType(name)
    real_file = __file__
    mod.__getattr__ = lambda k: _Any()
    mod.__file__ = real_file
    sys.modules[name] = mod


for _m in ("gradio", "gradio_client", "gradio.blocks", "gradio.events"):
    _install_mock(_m)
if not _module_available("aiosqlite"):
    m = types.ModuleType("aiosqlite")
    m.connect = lambda *a, **kw: None
    sys.modules["aiosqlite"] = m

from muphrid import gradio_app, hardware  # noqa: E402


def _fake_wintypes():
    wt = types.ModuleType("ctypes.wintypes")
    wt.DWORD = int
    return wt


class RamWindowsTests(unittest.TestCase):
    def _run(self, win: bool, kernel32=None):
        fake_ctypes = types.ModuleType("ctypes")
        fake_ctypes.Structure = type("Structure", (object,), {})
        fake_ctypes.sizeof = lambda t: 64
        fake_ctypes.c_ulonglong = int
        fake_ctypes.byref = lambda x: x
        if kernel32 is None:
            kernel32 = mock.MagicMock()
        fake_ctypes.windll = types.SimpleNamespace(kernel32=kernel32)
        old_ctypes = sys.modules.get("ctypes")
        sys.modules["ctypes"] = fake_ctypes
        sys.modules["ctypes.wintypes"] = _fake_wintypes()
        orig_platform = sys.platform
        if win:
            sys.platform = "win32"
        try:
            with mock.patch.dict("sys.modules", {"psutil": None}):
                return gradio_app._hardware_lines()
        finally:
            sys.platform = orig_platform
            if old_ctypes is not None:
                sys.modules["ctypes"] = old_ctypes
            else:
                sys.modules.pop("ctypes", None)
            sys.modules.pop("ctypes.wintypes", None)

    def test_windows_ram_detected(self):
        k32 = mock.MagicMock()

        def gms(ref):
            ref.ullTotalPhys = 32 * 1024 ** 3
            ref.ullAvailPhys = 8 * 1024 ** 3
            return 1

        k32.GlobalMemoryStatusEx.side_effect = gms
        lines = self._run(win=True, kernel32=k32)
        ram = [l for l in lines if l.startswith("- **RAM:**")]
        self.assertEqual(len(ram), 1)
        self.assertIn("32.0 GB", ram[0])
        self.assertIn("24.0 GB", ram[0])  # in uso = 32-8

    def test_windows_ram_api_fails(self):
        k32 = mock.MagicMock()
        k32.GlobalMemoryStatusEx.return_value = 0
        lines = self._run(win=True, kernel32=k32)
        ram = [l for l in lines if l.startswith("- **RAM:**")]
        self.assertEqual(len(ram), 1)
        self.assertIn("non rilevabile", ram[0])

    def test_windows_ram_exception_no_crash(self):
        k32 = mock.MagicMock()
        k32.GlobalMemoryStatusEx.side_effect = OSError("boom")
        lines = self._run(win=True, kernel32=k32)
        ram = [l for l in lines if l.startswith("- **RAM:**")]
        self.assertEqual(len(ram), 1)
        self.assertIn("non rilevabile", ram[0])

    def test_linux_path_unchanged(self):
        lines = self._run(win=False)
        ram = [l for l in lines if l.startswith("- **RAM:**")]
        self.assertEqual(len(ram), 1)
        self.assertTrue("RAM" in ram[0])

    def test_real_import_and_call(self):
        hardware.reset_cache()
        lines = gradio_app._hardware_lines()
        self.assertTrue(any("RAM" in l for l in lines))


if __name__ == "__main__":
    unittest.main(verbosity=2)
