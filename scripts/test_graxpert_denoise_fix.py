"""Functional tests for the GraXpert denoising fix (noise_reduction.py).

What went wrong and what is verified here:
1. `ai_version` is passed to GraXpert 3.0.2 with default "2.0.0". GraXpert
   validates the version at argparse time against the locally cached models
   AND the remote S3 list; a version neither cached nor reachable makes the
   CLI exit(2) with an argparse usage error before any inference. The fix
   omits `-ai_version` when the agent leaves it empty, so GraXpert resolves
   its own default. These tests pin the new behavior.
2. On failure the REAL GraXpert output (exit code, stdout+stderr) must land
   in the app log AND in the raised error — before the fix, the app log
   only showed the loop-protection error, never GraXpert's own output.
3. The `-gpu false` flag syntax is confirmed against the GraXpert 3.0.2
   source (argparse: `-gpu/--gpu_acceleration`, choices true/false).
"""
from __future__ import annotations

import sys, types, unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")

from muphrid import hardware
from muphrid.hardware import HardwareInfo, reset_cache


def _install_optional_stubs():
    for modname in ("astropy", "astropy.io", "astropy.io.fits", "numpy"):
        try:
            __import__(modname)
        except Exception:
            sys.modules[modname] = types.ModuleType(modname)


def _fake_image(stem="img"):
    p = mock.MagicMock()
    p.parent = Path("/tmp")
    p.stem = stem
    p.exists.return_value = True
    return p


def _patched_run(fake_run):
    """Common patch set for _run_graxpert_denoise. Returns (patches, run_mock)."""
    import muphrid.tools.linear.noise_reduction as nr

    run_mock = mock.patch.object(nr.subprocess, "run", return_value=fake_run)
    return (
        mock.patch.object(hardware, "get_hardware_info",
                          return_value=HardwareInfo(os_name="Windows")),
        mock.patch.object(nr, "load_settings",
                          return_value=types.SimpleNamespace(graxpert_bin="graxpert")),
        run_mock,
        mock.patch.object(nr, "_apply_zero_pedestal", return_value=0),
    )


def _run_denoise(opts, fake_run):
    """Run _run_graxpert_denoise with mocked filesystem/paths."""
    import pathlib
    import shutil as real_shutil
    import muphrid.tools.linear.noise_reduction as nr

    orig = (pathlib.Path.unlink, pathlib.Path.rename, pathlib.Path.exists, real_shutil.copy2, real_shutil.move)
    pathlib.Path.unlink = lambda self, **kw: None
    pathlib.Path.rename = lambda self, tgt: None
    pathlib.Path.exists = lambda self: bool(output_exists_v[0])
    real_shutil.copy2 = lambda *a, **kw: None
    real_shutil.move = lambda *a, **kw: None
    output_exists_v = [fake_run.returncode == 0]

    patches = _patched_run(fake_run)
    try:
        with patches[0], patches[1], patches[2] as run_mock, patches[3], \
             mock.patch.object(nr, "shutil", create=True):
            nr._run_graxpert_denoise(_fake_image(), opts)
    finally:
        (pathlib.Path.unlink, pathlib.Path.rename, pathlib.Path.exists, real_shutil.copy2, real_shutil.move) = orig
    return run_mock


class GraXpertCommandSyntaxTests(unittest.TestCase):
    """The command built must match GraXpert 3.0.2's argparse contract."""

    def setUp(self):
        reset_cache()

    def tearDown(self):
        reset_cache()

    def test_ai_version_empty_flag_omitted(self):
        """Empty ai_version → no -ai_version flag at all (GraXpert picks default)."""
        import muphrid.tools.linear.noise_reduction as nr
        run_mock = _run_denoise(
            nr.GraXpertDenoiseOptions(strength=0.6, ai_version="", gpu=True),
            types.SimpleNamespace(returncode=0, stdout="", stderr=""),
        )
        cmd = run_mock.call_args[0][0]
        self.assertNotIn("-ai_version", cmd)
        self.assertEqual(cmd[0], "graxpert")
        self.assertEqual(cmd[cmd.index("-cmd") + 1], "denoising")
        self.assertIn("-cli", cmd)
        self.assertEqual(cmd[cmd.index("-strength") + 1], "0.6")
        self.assertEqual(cmd[cmd.index("-batch_size") + 1], "4")
        self.assertEqual(cmd[cmd.index("-gpu") + 1], "false")
        # positional filename must come LAST
        self.assertEqual(cmd[-1], str(Path("/tmp") / "img_graxpert_input.fits"))

    def test_ai_version_present_flag_passed(self):
        """Explicit ai_version → flag passed unchanged."""
        import muphrid.tools.linear.noise_reduction as nr
        run_mock = _run_denoise(
            nr.GraXpertDenoiseOptions(strength=0.6, ai_version="2.0.0", gpu=True),
            types.SimpleNamespace(returncode=0, stdout="", stderr=""),
        )
        cmd = run_mock.call_args[0][0]
        self.assertEqual(cmd[cmd.index("-ai_version") + 1], "2.0.0")

    def test_gpu_flag_syntax_matches_graxpert_302(self):
        """GraXpert 3.0.2 argparse: -gpu/--gpu_acceleration, choices true/false."""
        import muphrid.tools.linear.noise_reduction as nr
        run_mock = _run_denoise(
            nr.GraXpertDenoiseOptions(strength=0.5, ai_version="", gpu=True),
            types.SimpleNamespace(returncode=0, stdout="", stderr=""),
        )
        cmd = run_mock.call_args[0][0]
        i = cmd.index("-gpu")
        self.assertEqual(cmd[i + 1], "false")  # CPU-only test machine


class GraXpertErrorVisibilityTests(unittest.TestCase):
    """Failure must surface the REAL GraXpert output in log + raised error."""

    def setUp(self):
        reset_cache()

    def tearDown(self):
        reset_cache()

    def test_stderr_surfaced_in_error_and_log(self):
        import muphrid.tools.linear.noise_reduction as nr
        err_output = "usage: GraXpert Denoising [-h] ... error: provided version neither found locally or remotely"
        fake = types.SimpleNamespace(returncode=2, stdout="", stderr=err_output)
        with self.assertLogs(nr.logger, level="ERROR") as logs:
            with self.assertRaises(RuntimeError) as ctx:
                # re-run with the error-fake: need raise path; call helper again
                import pathlib, shutil as real_shutil
                patches = _patched_run(fake)
                orig = (pathlib.Path.unlink, pathlib.Path.rename, pathlib.Path.exists, real_shutil.copy2)
                pathlib.Path.unlink = lambda self, **kw: None
                pathlib.Path.rename = lambda self, tgt: None
                pathlib.Path.exists = lambda self: False
                real_shutil.copy2 = lambda *a, **kw: None
                try:
                    with patches[0], patches[1], patches[2], patches[3], \
                         mock.patch.object(nr, "shutil", create=True):
                        nr._run_graxpert_denoise(_fake_image(),
                            nr.GraXpertDenoiseOptions(strength=0.5, ai_version="9.9.9", gpu=True))
                finally:
                    (pathlib.Path.unlink, pathlib.Path.rename, pathlib.Path.exists, real_shutil.copy2) = orig
        msg = str(ctx.exception)
        self.assertIn("exit 2", msg)
        self.assertIn(err_output, msg)
        joined = "\n".join(logs.output)
        self.assertIn(err_output, joined)
        self.assertIn("Command:", joined)

    def test_missing_output_surfaced(self):
        import muphrid.tools.linear.noise_reduction as nr
        fake = types.SimpleNamespace(returncode=0, stdout="done", stderr="")
        # output file does not exist even though exit==0
        import pathlib, shutil as real_shutil
        patches = _patched_run(fake)
        orig = (pathlib.Path.unlink, pathlib.Path.rename, pathlib.Path.exists, real_shutil.copy2)
        pathlib.Path.unlink = lambda self, **kw: None
        pathlib.Path.rename = lambda self, tgt: None
        pathlib.Path.exists = lambda self: False
        real_shutil.copy2 = lambda *a, **kw: None
        try:
            with patches[0], patches[1], patches[2], patches[3], \
                 mock.patch.object(nr, "shutil", create=True), \
                 self.assertLogs(nr.logger, level="ERROR"), \
                 self.assertRaises(FileNotFoundError) as ctx:
                nr._run_graxpert_denoise(_fake_image(),
                    nr.GraXpertDenoiseOptions(strength=0.5, ai_version="", gpu=True))
        finally:
            (pathlib.Path.unlink, pathlib.Path.rename, pathlib.Path.exists, real_shutil.copy2) = orig
        self.assertIn("did not produce", str(ctx.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
