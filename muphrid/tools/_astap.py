"""
ASTAP adapter — native astrometric solving via the ASTAP command-line solver.

Muphrid's default plate solver is Siril's `platesolve` command (see
muphrid/tools/utility/plate_solve.py). Siril's default solving path relies on
online catalogs (Gaia, NOMAD, ...) queried over the network, and the
`-localasnet` path requires a local Astrometry.net install with index
files. On machines where Siril's online solving is unreliable (slow/unstable
network, proxy, Siril catalog misconfiguration) the ASTAP solver is the
robust local alternative: a single native Windows executable plus one
offline star database, invoked with a flat CLI:

    astap.exe -f image.fit -r 5 -fov 1.2 -spd 130 -z 0 -update

On success ASTAP writes the full WCS solution into the FITS header
(CRVAL1/CRVAL2, CD matrix) when `-update` is given, so Muphrid reads it
with the canonical `_read_wcs_from_fits` reader — identical interface to
the Siril path.

References (verified 2026-12):
  * CLI parameters: https://www.hnsky.org/astap.htm#astap_command_line
  * Exit codes:     0 solved, 1 no solution, 2 not enough stars detected,
                    16 error reading image, 32 no star database found,
                    33 error reading star database, 34 error updating file.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# ── Binary discovery ──────────────────────────────────────────────────────────

_WINDOWS = sys.platform.startswith("win")
_MACOS = sys.platform == "darwin"

# ASTAP installs at C:\Program Files\astap by default (Windows) and
# /usr/local/opt/astap (macOS). The barebone CLI download (astap_cli.zip)
# has no installer, so a user-chosen folder via ASTAP_BIN is common.
KNOWN_ASTAP_PATHS: tuple[str, ...] = (
    r"C:\Program Files\astap\astap.exe",
    r"C:\Program Files (x86)\astap\astap.exe",
    r"C:\astap\astap.exe",
    "/usr/local/opt/astap/astap",
    "/usr/local/bin/astap",
    "/usr/bin/astap",
    "/Applications/ASTAP.app/Contents/MacOS/astap",
)


def find_astap_bin(env_var: str = "ASTAP_BIN") -> str | None:
    """Locate the ASTAP executable.

    Order: (1) the .env variable (must exist as a file or be resolvable),
    (2) well-known install locations, (3) shutil.which() on PATH.
    Returns the resolved path or None. Never raises.
    """
    env_val = os.environ.get(env_var, "").strip()
    if env_val and (os.path.isfile(env_val) or shutil.which(env_val)):
        return env_val
    for p in KNOWN_ASTAP_PATHS:
        if os.path.isfile(p):
            return p
    return shutil.which("astap.exe" if _WINDOWS else "astap")


# ── Command builder ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class AstapSolveOptions:
    """Options mapped onto ASTAP CLI flags (hnsky.org/astap.htm#astap_command_line)."""

    search_radius_deg: float = 5.0      # -r  (square search pattern radius)
    downsample: int = 0                 # -z  (0 = auto)
    max_stars: int = 500                # -s
    quad_tolerance: float | None = None # -t  (None = ASTAP default 0.007)
    min_star_size_arcsec: float | None = None  # -m (filter hot pixels)


def build_astap_cmd(
    astap_bin: str,
    image_path: Path,
    search_radius_deg: float = 5.0,
    downsample: int = 0,
    fov_deg: float | None = None,
    ra_hours: float | None = None,
    dec_deg: float | None = None,
    max_stars: int = 500,
) -> list[str]:
    """Build the ASTAP argv list. Pure function — no I/O.

    -f    image to solve (FITS)
    -r    square search radius in degrees
    -fov  field height in degrees (0/auto omitted when unknown)
    -ra   right ascension in HOURS (ASTAP units — convert from degrees!)
    -spd  south pole distance = dec + 90 (always positive)
    -z    downsample factor, 0 = auto
    -s    max stars for the solution
    -update  write the WCS solution back into the FITS header
    """
    cmd: list[str] = [
        astap_bin,
        "-f", str(image_path),
        "-r", f"{search_radius_deg:g}",
        "-z", str(downsample),
        "-s", str(max_stars),
        "-update",
    ]
    if fov_deg is not None and fov_deg > 0:
        cmd += ["-fov", f"{fov_deg:.4f}"]
    if ra_hours is not None and 0.0 <= ra_hours < 24.0:
        cmd += ["-ra", f"{ra_hours:.6f}"]
    if dec_deg is not None and -90.0 <= dec_deg <= 90.0:
        cmd += ["-spd", f"{dec_deg + 90.0:.6f}"]
    return cmd


def fov_from_scale(height_px: int, pixel_size_um: float, focal_length_mm: float) -> float | None:
    """Field of view height in degrees from sensor geometry (small-angle).

    fov_deg = (pixel_size_um * height_px / 1000) / focal_length_mm  [rad]
              converted to degrees. Returns None on non-positive inputs.
    """
    if height_px <= 0 or pixel_size_um <= 0 or focal_length_mm <= 0:
        return None
    fov_rad = (pixel_size_um * height_px / 1000.0) / focal_length_mm
    return math.degrees(fov_rad)


# ── Solver invocation ─────────────────────────────────────────────────────────

_ASTAP_EXIT_CODES: dict[int, str] = {
    0: "solved",
    1: "no solution found",
    2: "not enough stars detected in the image",
    16: "error reading the image file",
    32: "no star database found — install one (D05/D20/D50/D80)",
    33: "error reading the star database",
    34: "error writing the solution back to the input file",
}


class AstapError(RuntimeError):
    """Raised when the ASTAP solver fails. Carries the exit code meaning."""

    def __init__(self, message: str, exit_code: int, stdout: str) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.stdout = stdout


def solve_with_astap(
    image_path: Path,
    astap_bin: str,
    *,
    search_radius_deg: float = 5.0,
    downsample: int = 0,
    fov_deg: float | None = None,
    ra_hours: float | None = None,
    dec_deg: float | None = None,
    timeout: int = 120,
) -> subprocess.CompletedProcess:
    """Run ASTAP on `image_path` with -update so the WCS lands in the header.

    Raises AstapError on non-zero exit (with the documented exit-code
    meaning) or on timeout/launch failure. On success the caller reads the
    WCS from the same FITS file via the canonical _read_wcs_from_fits.
    """
    cmd = build_astap_cmd(
        astap_bin=astap_bin,
        image_path=image_path,
        search_radius_deg=search_radius_deg,
        downsample=downsample,
        fov_deg=fov_deg,
        ra_hours=ra_hours,
        dec_deg=dec_deg,
    )
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise AstapError(
            f"ASTAP timed out after {timeout}s", exit_code=-1, stdout="",
        ) from exc
    except OSError as exc:
        raise AstapError(
            f"Could not launch ASTAP at '{astap_bin}': {exc}",
            exit_code=-1, stdout="",
        ) from exc

    if proc.returncode != 0:
        meaning = _ASTAP_EXIT_CODES.get(
            proc.returncode, f"unknown ASTAP error {proc.returncode}"
        )
        raise AstapError(
            f"ASTAP failed: {meaning} (exit code {proc.returncode})",
            exit_code=proc.returncode,
            stdout=(proc.stdout or "") + (proc.stderr or ""),
        )
    return proc
