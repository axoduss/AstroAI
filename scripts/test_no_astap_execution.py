"""Regression test: ASTAP must NEVER be executed at import/detection time.

ASTAP is a GUI app: any unrecognized CLI flag opens its window. Detection
(muphrid.doctor.detect_tool for the ASTAP spec) must only check that the
binary file exists. Run from the repo root:

    uv run python scripts/test_no_astap_execution.py
"""

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class NoAstapExecution(unittest.TestCase):
    def test_detect_tool_never_runs_astap(self):
        from muphrid import doctor

        with mock.patch.object(
            doctor.os.path, "isfile", side_effect=lambda p: "astap" in p.lower()
        ), mock.patch.object(
            doctor.shutil, "which", return_value="/fake/bin/astap"
        ), mock.patch.object(
            doctor.subprocess, "run",
            side_effect=AssertionError("subprocess.run was called at detection time"),
        ) as mock_run:
            status = doctor.detect_tool(doctor.ASTAP)
        mock_run.assert_not_called()
        self.assertEqual(status.version, "")
        self.assertTrue(status.found, "ASTAP should be found via known-path/PATH mock")

    def test_astap_spec_has_probing_disabled(self):
        from muphrid import doctor
        self.assertFalse(doctor.ASTAP.probe_version)
        self.assertEqual(doctor.ASTAP.probe_args, ())

    def test_other_tools_still_probed(self):
        from muphrid import doctor
        for spec in doctor.TOOLS:
            if spec is not doctor.ASTAP:
                self.assertTrue(spec.probe_version, spec.name)

    def test_found_without_execution_reports_version_unavailable(self):
        from muphrid import doctor
        status = doctor.detect_tool(doctor.ASTAP)
        report = doctor._format_status(status)
        if status.found:
            self.assertIn("version not available", report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
