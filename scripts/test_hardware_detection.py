"""
Functional tests for muphrid.hardware + its integration points.

Run from the project root:
    uv run python scripts/test_hardware_detection.py

Covers (mocked where hardware is absent):
  1. get_hardware_info(): CPU-only verdict, forced-CPU verdict,
     DirectML-detected verdict, CUDA-detected verdict.
  2. graxpert_gpu_enabled() / starnet_acceleration() per verdict.
  3. doctor_hardware_lines() renders and never raises.
  4. noise_reduction._run_graxpert_denoise passes -gpu false on CPU-only
     machines (subprocess mocked).
  5. star_removal._run_starnet reports CPU acceleration (settings mocked).
"""
from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, ".")

# Defensive: on some setups the user site-packages (where langchain_core &
# friends live) is not on sys.path when running from a different cwd.
import os as _os
import site as _site

_user_site = _os.environ.get("PYTHONUSERBASE", "") and _os.path.join(
    _os.environ["PYTHONUSERBASE"], "lib", "python3.11", "site-packages"
)
for _sp in (_site.getusersitepackages(), _user_site):
    if _sp and _sp not in sys.path and _os.path.isdir(_sp):
        sys.path.append(_sp)

# Defensive: user site-packages from the HOME dir (e.g. /workspace/.local) is
# sometimes not on sys.path either when the script runs from a different cwd.
import pathlib as _pathlib
_candidates = [
    _pathlib.Path.home() / ".local" / "lib" / "python3.11" / "site-packages",
    _pathlib.Path("/") / "workspace" / ".local" / "lib" / "python3.11" / "site-packages",
    _pathlib.Path("/") / "root" / ".local" / "lib" / "python3.11" / "site-packages",
]
for _sp in _candidates:
    try:
        _ok = _sp.is_dir()
    except PermissionError:
        continue
    if _ok and str(_sp) not in sys.path:
        sys.path.append(str(_sp))

from muphrid import hardware
from muphrid.hardware import (
    HardwareInfo,
    doctor_hardware_lines,
    get_hardware_info,
    graxpert_gpu_enabled,
    reset_cache,
    starnet_acceleration,
)


def _patch_torch(cuda: bool, dml_count: int | None):
    """Patch the torch / torch_directml imports inside muphrid.hardware."""
    torch_mod = types.ModuleType("torch")
    torch_mod.cuda = types.SimpleNamespace(
        is_available=lambda: cuda,
        device_count=lambda: 1 if cuda else 0,
    )
    mods = {"torch": torch_mod}
    if dml_count is not None:
        dml_mod = types.ModuleType("torch_directml")
        dml_mod.device_count = lambda: dml_count
        mods["torch_directml"] = dml_mod
    return mock.patch.dict("sys.modules", mods)


class HardwareDetectionTests(unittest.TestCase):
    def setUp(self):
        reset_cache()
        # Force CPU unless a test overrides it.
        self._env = mock.patch.dict("os.environ", {}, clear=False)
        self._env.start()
        import os
        os.environ.pop("MUPHIRD_FORCE_CPU", None)

    def tearDown(self):
        self._env.stop()
        reset_cache()

    def test_cpu_only_no_torch(self):
        # No torch in sys.modules at all: hardware must assume CPU-only.
        with mock.patch.dict("sys.modules", {"torch": None, "torch_directml": None}):
            info = get_hardware_info()
        self.assertFalse(info.gpu_available)
        self.assertFalse(info.torch_available)
        self.assertIn("PyTorch is not importable", info.notes[0])

    def test_cpu_only_torch_no_devices(self):
        with _patch_torch(cuda=False, dml_count=0):
            info = get_hardware_info()
        self.assertTrue(info.torch_available)
        self.assertFalse(info.gpu_available)
        self.assertEqual(info.gpu_kind, "none detected (CPU only)")
        self.assertFalse(graxpert_gpu_enabled())
        self.assertEqual(starnet_acceleration(), "CPU")

    def test_directml_detected(self):
        with _patch_torch(cuda=False, dml_count=1):
            info = get_hardware_info()
        self.assertTrue(info.gpu_available)
        self.assertEqual(info.gpu_kind, "DirectML (1 device)")
        self.assertTrue(graxpert_gpu_enabled())
        self.assertEqual(starnet_acceleration(), "GPU")

    def test_cuda_detected(self):
        with _patch_torch(cuda=True, dml_count=None):
            info = get_hardware_info()
        self.assertTrue(info.gpu_available)
        self.assertEqual(info.gpu_kind, "CUDA (1 device)")

    def test_forced_cpu(self):
        import os
        os.environ["MUPHIRD_FORCE_CPU"] = "1"
        with _patch_torch(cuda=True, dml_count=2):
            info = get_hardware_info()
        self.assertTrue(info.forced_cpu)
        self.assertFalse(info.gpu_available)  # even though CUDA "exists"
        self.assertFalse(graxpert_gpu_enabled())
        os.environ.pop("MUPHIRD_FORCE_CPU")

    def test_doctor_lines_render(self):
        with _patch_torch(cuda=False, dml_count=0):
            lines = doctor_hardware_lines()
        text = "\n".join(lines)
        self.assertIn("Hardware detected", text)
        self.assertIn("GraXpert denoising      : CPU", text)
        self.assertIn("GraXpert background-extr: CPU", text)
        self.assertIn("StarNet2                : CPU", text)


class GraXpertDenoiseFlagTests(unittest.TestCase):
    """_run_graxpert_denoise must pass -gpu false on CPU-only machines."""

    def setUp(self):
        reset_cache()

    def tearDown(self):
        reset_cache()

    def _run(self, gpu_requested: bool) -> list[str]:
        from muphrid.tools.linear import noise_reduction as nr

        # CPU-only verdict, regardless of what this test machine has.
        with mock.patch.object(
            hardware, "get_hardware_info",
            return_value=HardwareInfo(os_name="Windows"),
        ), mock.patch.object(
            nr, "load_settings",
            return_value=types.SimpleNamespace(graxpert_bin="graxpert"),
        ), mock.patch.object(
            nr.subprocess, "run",
            return_value=types.SimpleNamespace(returncode=0, stdout="", stderr=""),
        ) as fake_run, mock.patch.object(
            nr, "shutil", create=True,
        ), mock.patch.object(
            nr, "_apply_zero_pedestal", return_value=0,
        ):
            # Build a fake image path; the file must exist for shutil.copy2 —
            # shutil is mocked out so only Path existence for output matters.
            p = mock.MagicMock()
            p.parent = __import__("pathlib").Path("/tmp")
            p.stem = "img"
            p.exists.return_value = True
            opts = nr.GraXpertDenoiseOptions(strength=0.5, gpu=gpu_requested)
            # stub unlink/rename on the pathlib objects via fake cwd — easier:
            # replace Path methods used. Path.exists must return True for the
            # output check (subprocess is mocked, so no real file appears).
            import pathlib
            orig_unlink = pathlib.Path.unlink
            orig_rename = pathlib.Path.rename
            orig_exists = pathlib.Path.exists
            orig_copy = __import__("shutil").copy2
            pathlib.Path.unlink = lambda self, **kw: None
            pathlib.Path.rename = lambda self, tgt: None
            pathlib.Path.exists = lambda self: True
            import shutil as real_shutil
            real_shutil.copy2 = lambda *a, **kw: None
            try:
                nr._run_graxpert_denoise(p, opts)
            finally:
                pathlib.Path.unlink = orig_unlink
                pathlib.Path.rename = orig_rename
                pathlib.Path.exists = orig_exists
                real_shutil.copy2 = orig_copy
        return fake_run.call_args[0][0]

    def test_gpu_false_passed_on_cpu_only(self):
        cmd = self._run(gpu_requested=True)
        self.assertIn("-gpu", cmd)
        self.assertEqual(cmd[cmd.index("-gpu") + 1], "false")

    def test_gpu_false_even_if_requested_when_no_gpu(self):
        cmd = self._run(gpu_requested=False)
        self.assertEqual(cmd[cmd.index("-gpu") + 1], "false")


class StarNetReportingTests(unittest.TestCase):
    def test_run_starnet_reports_cpu(self):
        from muphrid.tools.nonlinear import star_removal as sr

        with mock.patch.object(
            hardware, "get_hardware_info",
            return_value=HardwareInfo(os_name="Windows"),
        ), mock.patch.object(
            sr, "load_settings",
            return_value=types.SimpleNamespace(
                starnet_bin="starnet2", starnet_weights="w.pt",
            ),
        ), mock.patch.object(
            sr.subprocess, "run",
            return_value=types.SimpleNamespace(
                returncode=0, stdout="Color image", stderr="",
            ),
        ) as fake_run, mock.patch("builtins.print") as fake_print:
            import pathlib
            orig_exists = pathlib.Path.exists
            pathlib.Path.exists = lambda self: True
            try:
                sr._run_starnet(pathlib.Path("a.tif"), pathlib.Path("b.tif"), None, False)
            finally:
                pathlib.Path.exists = orig_exists
        self.assertEqual(fake_run.call_args[0][0][0], "starnet2")
        printed = " ".join(str(c.args[0]) for c in fake_print.call_args_list)
        self.assertIn("running on CPU", printed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
