"""
Test funzionale: normalizzazione algoritmo Siril denoise (fix StuckLoop NL-Bayes).

Verifica:
 (a) 'NL-Bayes' → normalizzato a un algoritmo valido, senza chiamare Siril reale (mock)
 (b) algoritmi già validi passano invariati
 (c) nome sconosciuto → fallback 'standard' LOGGATO (warning)
 (d) errori Siril NON legati all'algoritmo propagano
"""
import logging
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, "/workspace/repo_denorm")

from muphrid.tools.linear import noise_reduction as nr


class _Opts:
    """SirilDenoiseOptions-like stub (evita dipendenze pesanti all'import)."""
    def __init__(self, algorithm, modulation=0.9, sos_iterations=3,
                 use_vst=False, independent_channels=False, apply_cosmetic=True):
        self.algorithm = algorithm
        self.modulation = modulation
        self.sos_iterations = sos_iterations
        self.use_vst = use_vst
        self.independent_channels = independent_channels
        self.apply_cosmetic = apply_cosmetic


class TestNormalizeAlgorithm(unittest.TestCase):
    def test_a_nlbayes_normalized(self):
        for raw in ("NL-Bayes", "nl-bayes", "  NL_Bayes ", "nlmeans", "GraXpert"):
            out = nr._normalize_siril_algorithm(raw)
            self.assertIn(out, nr.SIRIL_DENOISE_ALGORITHMS, raw)
            self.assertEqual(out, "standard", raw)

    def test_b_valid_pass_through(self):
        self.assertEqual(nr._normalize_siril_algorithm("standard"), "standard")
        self.assertEqual(nr._normalize_siril_algorithm("da3d"), "da3d")
        self.assertEqual(nr._normalize_siril_algorithm("sos"), "sos")
        self.assertEqual(nr._normalize_siril_algorithm("  DA3D "), "da3d")

    def test_c_unknown_fallback_logged(self):
        with self.assertLogs(nr.logger, level="WARNING") as cm:
            out = nr._normalize_siril_algorithm("magic-denoiser")
        self.assertEqual(out, "standard")
        joined = "\n".join(cm.output)
        self.assertIn("magic-denoiser", joined)
        self.assertIn("standard", joined)

    def test_run_siril_denoise_nlbayes_calls_siril_with_valid_cmd(self):
        captured = {}
        def fake_run_siril_script(commands, working_dir=None, timeout=None):
            captured["commands"] = commands
            return mock.Mock(stdout="")
        img = Path("/tmp/img_a")
        with mock.patch.object(nr, "run_siril_script", side_effect=fake_run_siril_script), \
             mock.patch.object(Path, "exists", return_value=True):
            nr._run_siril_denoise(img, _Opts("NL-Bayes"), "/tmp/work")
        denoise_cmd = [c for c in captured["commands"] if c.startswith("denoise")][0]
        self.assertEqual(denoise_cmd, "denoise -mod=0.9")

    def test_run_siril_denoise_sos(self):
        captured = {}
        def fake_run_siril_script(commands, working_dir=None, timeout=None):
            captured["commands"] = commands
            return mock.Mock(stdout="")
        img = Path("/tmp/img_b")
        with mock.patch.object(nr, "run_siril_script", side_effect=fake_run_siril_script), \
             mock.patch.object(Path, "exists", return_value=True):
            nr._run_siril_denoise(img, _Opts("SOS", sos_iterations=5), "/tmp/work")
        denoise_cmd = [c for c in captured["commands"] if c.startswith("denoise")][0]
        self.assertEqual(denoise_cmd, "denoise -mod=0.9 -sos=5")

    def test_d_non_algorithm_siril_error_propagates(self):
        img = Path("/tmp/img_c")
        with mock.patch.object(
            nr, "run_siril_script",
            side_effect=nr.SirilError("siril: image load failed", None),
        ):
            with self.assertRaises(nr.SirilError):
                nr._run_siril_denoise(img, _Opts("NL-Bayes"), "/tmp/work")


if __name__ == "__main__":
    unittest.main(verbosity=2)
