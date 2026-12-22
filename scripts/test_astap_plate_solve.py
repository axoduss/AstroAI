#!/usr/bin/env python3
"""
Test for the ASTAP backend of plate_solve.

Run from project root:
    uv run python scripts/test_astap_plate_solve.py

ASTAP itself is not needed: the subprocess call is replaced by a stand-in that
writes a known WCS into the FITS copy, the way `astap -update` does.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from astropy.io import fits

from muphrid import doctor
from muphrid.graph import registry
from muphrid.tools import _astap
from muphrid.tools.utility import plate_solve as ps

SCALE_ARCSEC = 2.0
PIXEL_UM = 3.76


def fake_run(exit_code):
    def run(cmd, **kwargs):
        image = Path(cmd[cmd.index("-f") + 1])
        image.with_suffix(".ini").write_text("PLTSOLVD=T\n")
        if exit_code == 0:
            with fits.open(image, mode="update") as hdul:
                h = hdul[0].header
                h["CTYPE1"], h["CTYPE2"] = "RA---TAN", "DEC--TAN"
                h["CRVAL1"], h["CRVAL2"] = 83.82, -5.39
                h["CRPIX1"], h["CRPIX2"] = 32.0, 24.0
                h["CD1_1"], h["CD1_2"] = -SCALE_ARCSEC / 3600, 0.0
                h["CD2_1"], h["CD2_2"] = 0.0, SCALE_ARCSEC / 3600
                h["PLTSOLVD"] = True
        return subprocess.CompletedProcess(cmd, exit_code, "", "")
    return run


def solve(tmp: Path, exit_code: int):
    image = tmp / "stack.fit"
    fits.writeto(image, np.zeros((3, 48, 64), dtype=np.float32), overwrite=True)
    before = image.read_bytes()
    state = {"dataset": {"working_dir": str(tmp)}, "paths": {"current_image": str(image)}}
    equipment = {
        "focal_length_mm": 400.0,
        "pixel_size_um": PIXEL_UM,
        "target_coords": {"ra": 83.82, "dec": -5.39},
    }
    with mock.patch.object(ps, "equipment_from_state", return_value=equipment), \
         mock.patch.object(ps, "find_astap_bin", return_value="astap"), \
         mock.patch.object(_astap.subprocess, "run", side_effect=fake_run(exit_code)):
        command = ps.plate_solve.func(use_astap=True, tool_call_id="t", state=state)

    assert image.read_bytes() == before, "user image was modified"
    assert sorted(p.name for p in tmp.iterdir()) == ["stack.fit"], "temp files left behind"
    return command.update, json.loads(command.update["messages"][0].content)


def main() -> int:
    assert "use_astap" in ps.plate_solve.args
    assert ps.plate_solve in registry.all_tools()

    cmd = _astap.build_astap_cmd("astap", Path("a.fit"), ra_hours=5.588, dec_deg=-5.39)
    assert cmd[cmd.index("-spd") + 1] == "84.610000"

    with tempfile.TemporaryDirectory() as d:
        update, summary = solve(Path(d), exit_code=0)
        assert summary["status"] == "solved" and summary["solver"] == "astap"
        assert abs(update["metadata"]["pixel_scale"] - SCALE_ARCSEC) < 1e-6
        assert abs(summary["measured_focal_length_mm"] - PIXEL_UM * 206.265 / SCALE_ARCSEC) < 1e-6

        update, summary = solve(Path(d), exit_code=1)
        assert summary["status"] == "failed"
        assert update["metadata"]["plate_solve_coords"] is None

    # ASTAP is optional: its absence must not fail the dependency check.
    statuses = doctor.detect_all()
    for s in statuses:
        s.found = s.spec is not doctor.ASTAP
        s.weights_found = True
    assert doctor.all_ok(statuses)

    print("OK: ASTAP plate_solve backend")
    return 0


if __name__ == "__main__":
    sys.exit(main())
