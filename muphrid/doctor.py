"""
Doctor — detection, status report, and assisted installation for the external
tools Muphrid orchestrates: Siril, GraXpert, StarNet2, ExifTool, and the
ASTAP astrometric plate solver.

Run standalone (prints a full report with per-OS install instructions):

    uv run python -m muphrid.doctor

Or from Python:

    from muphrid.doctor import run_doctor
    run_doctor()            # returns (report_text, all_ok)
    report = doctor_report()  # report text only

Design notes
------------
* Detection order per tool: (1) the .env variable if set (SIRIL_BIN,
  GRAXPERT_BIN, STARNET_BIN, EXIFTOOL_BIN) — the binary must exist AND run;
  (2) well-known per-OS install locations; (3) shutil.which().
* Version probing uses short timeouts and never raises: a tool that exists
  but cannot be version-probed is still reported as FOUND.
* Pure os.path / shutil / sys.platform — no OS-specific shell commands —
  so the same module works on Windows, macOS, and Linux.
* Windows 11 is the primary target: the report leads with winget commands
  (where packages exist) and Windows-typical paths. macOS/Linux notes are
  printed after the Windows ones.
* This module NEVER installs anything by itself. It only prints commands
  for the user to copy. (No --install flag on purpose: automated installs
  of third-party astronomy software from a script is more risk than help.)
* This module does not touch muphrid.config.check_dependencies(); it
  complements it. config.py's startup check stays authoritative for
  hard failures; doctor gives the full picture plus install instructions.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from muphrid.hardware import doctor_hardware_lines

# ── Constants ──────────────────────────────────────────────────────────────────

_WINDOWS = sys.platform.startswith("win")
_MACOS = sys.platform == "darwin"
_LINUX = sys.platform.startswith("linux")

# How long a version probe may run before we give up (seconds).
_PROBE_TIMEOUT = 5


def _home_paths(*parts: str) -> str:
    return str(os.path.join(str(os.path.expanduser("~")), *parts))


def display_path(path: str | None) -> str:
    """Normalize a tool path for DISPLAY only (GUI "Sistema" tab, doctor report).

    Windows accepts both separators, so execution is unaffected; we show
    forward slashes everywhere (posix style) for visual consistency — the
    same convention the doctor's own .env advice uses (ASTAP_BIN=C:/...).
    Never raises: falls back to the input string.
    """
    try:
        if not path:
            return ""
        # normpath first (resolves .. and duplicates), then force forward
        # slashes so the result is identical on Windows, macOS and Linux —
        # pathlib alone would keep backslashes when run on POSIX.
        return os.path.normpath(path).replace("\\", "/")
    except Exception:
        return path or ""


# ── Tool catalogue ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ToolSpec:
    """Static description of one external tool Muphrid depends on."""

    name: str                    # human-readable name
    env_var: str                 # .env variable Muphrid reads
    env_var_weights: str = ""    # optional companion variable (StarNet weights)
    probe_args: tuple[str, ...] = ("--version",)   # args for a version probe
    probe_version: bool = True   # False: never execute the binary (GUI apps)
    purpose: str = ""

    # Windows 11 (primary platform)
    win_paths: tuple[str, ...] = ()
    winget_id: str = ""          # winget package id, "" when none exists
    win_download: str = ""

    # macOS
    mac_paths: tuple[str, ...] = ()
    mac_brew: str = ""           # brew install command, "" when no formula/cask
    mac_download: str = ""

    # Linux
    linux_paths: tuple[str, ...] = ()
    linux_pkg: str = ""          # apt command (or note), "" when none
    linux_download: str = ""

    optional: bool = False       # reported, but never fails the check


SIRIL = ToolSpec(
    name="Siril",
    env_var="SIRIL_BIN",
    probe_args=("--version",),
    purpose="Calibration, registration, stacking, background extraction. "
            "Muphrid requires Siril >= 1.4 and its CLI (siril-cli / siril.exe).",
    # Windows: the winget cask installs the GUI; siril.exe sits next to it.
    win_paths=(
        r"C:\Program Files\Siril\bin\siril.exe",
        r"C:\Program Files\Siril\bin\siril-cli.exe",
        r"C:\Program Files (x86)\Siril\bin\siril.exe",
    ),
    winget_id="Free-Astro.Siril",
    win_download="https://siril.org/download/",
    mac_paths=(
        "/Applications/Siril.app/Contents/MacOS/siril-cli",
        "/Applications/Siril.app/Contents/MacOS/Siril",
        "/opt/homebrew/bin/siril-cli",
        "/usr/local/bin/siril-cli",
    ),
    mac_brew="brew install --cask siril",
    mac_download="https://siril.org/download/",
    linux_paths=(
        "/usr/bin/siril-cli",
        "/usr/local/bin/siril-cli",
        "/app/bin/siril-cli",   # Flatpak layout
    ),
    linux_pkg="sudo apt install siril   # or the siril.org PPA for 1.4+: "
              "https://siril.org/download/ (Linux section)",
    linux_download="https://siril.org/download/",
)

GRAXPERT = ToolSpec(
    name="GraXpert",
    env_var="GRAXPERT_BIN",
    probe_args=("--version",),
    purpose="AI gradient removal and denoising. Muphrid requires GraXpert >= 3.0.",
    # Windows installer defaults to a per-user location; CLI binary inside 'cli'.
    win_paths=(
        r"C:\Program Files\GraXpert\cli\GraXpert.exe",
        r"C:\Program Files\GraXpert\GraXpert.exe",
        _home_paths("AppData", "Local", "Programs", "GraXpert", "cli", "GraXpert.exe"),
        _home_paths("AppData", "Local", "Programs", "GraXpert", "GraXpert.exe"),
    ),
    winget_id="",   # no winget package as of 2026
    win_download="https://github.com/Steffenhir/GraXpert/releases",
    mac_paths=(
        "/Applications/GraXpert.app/Contents/MacOS/GraXpert",
        "/Applications/GraXpert.app/Contents/MacOS/graxpert",
    ),
    mac_brew="",
    mac_download="https://github.com/Steffenhir/GraXpert/releases",
    linux_paths=(),
    linux_pkg="",
    linux_download="https://github.com/Steffenhir/GraXpert/releases",
)

STARNET2 = ToolSpec(
    name="StarNet2",
    env_var="STARNET_BIN",
    env_var_weights="STARNET_WEIGHTS",
    probe_args=("--help",),   # starnet2 has no --version flag
    purpose="Star removal and restoration workflows. Requires the StarNet2 "
            "standalone CLI binary plus its weights file (StarNet2_weights.pt).",
    # Windows build of StarNet2 is a zip you unpack anywhere; these are the
    # most common choices. STARNET_BIN in .env is the reliable way to point
    # Muphrid at it.
    win_paths=(
        r"C:\Tools\starnet2_windows\starnet2.exe",
        _home_paths("Tools", "starnet2_windows", "starnet2.exe"),
        _home_paths("Downloads", "starnet2_windows", "starnet2.exe"),
    ),
    winget_id="",   # no winget package as of 2026
    win_download="https://www.starnetastro.com/download/ (Windows build)",
    mac_paths=(
        _home_paths("Developer", "starnet2-mps", "starnet2"),
        "/usr/local/bin/starnet2",
    ),
    mac_brew="",
    mac_download="https://www.starnetastro.com/download/ (macOS MPS build)",
    linux_paths=(),
    linux_pkg="",
    linux_download="https://www.starnetastro.com/download/",
)

EXIFTOOL = ToolSpec(
    name="ExifTool",
    env_var="EXIFTOOL_BIN",   # optional override; config.py uses PATH
    probe_args=("-ver",),
    purpose="Reads EXIF metadata from camera RAW files. Muphrid requires "
            "ExifTool >= 12 on PATH.",
    # The winget installer (OliverBetz.ExifTool) installs exiftool(-k).exe in
    # its own folder and usually adds it to PATH.
    win_paths=(
        r"C:\Windows\exiftool.exe",
        _home_paths("AppData", "Local", "exiftool", "exiftool.exe"),
        r"C:\Program Files\exiftool\exiftool.exe",
        r"C:\exiftool\exiftool.exe",
    ),
    winget_id="OliverBetz.ExifTool",
    win_download="https://exiftool.org/",
    mac_paths=(
        "/usr/local/bin/exiftool",
        "/opt/homebrew/bin/exiftool",
    ),
    mac_brew="brew install exiftool",
    mac_download="https://exiftool.org/",
    linux_paths=(
        "/usr/bin/exiftool",
        "/usr/local/bin/exiftool",
    ),
    linux_pkg="sudo apt install libimage-exiftool-perl",
    linux_download="https://exiftool.org/",
)

# ASTAP is the local astrometric plate solver (fallback backend for the
# plate_solve tool). Not hard-required: the tool only needs it when the
# agent calls plate_solve with use_astap=True, so it is reported as a
# normal found/missing tool, not a startup blocker.
ASTAP = ToolSpec(
    name="ASTAP",
    env_var="ASTAP_BIN",
    optional=True,
    probe_args=(),
    # ASTAP is a GUI application, not a CLI tool: ANY unrecognised argument
    # (including "-version" / "--version" / "-?") makes it open its window
    # instead of printing to stdout. That meant every app start-up / Sistema
    # tab refresh popped an ASTAP window on screen. Detection is therefore
    # file-existence only — the binary is NEVER executed, and the version is
    # reported as not available. Real plate solving (plate_solve tool,
    # use_astap=True) still invokes astap.exe normally with the documented
    # CLI flags (-f/-r/-z/-s/-update), which do NOT open the GUI.
    probe_version=False,
    purpose="Local astrometric plate solver (native, offline). Used by the "
            "plate_solve tool with use_astap=True as an alternative to Siril's "
            "online-catalog solving. Requires the ASTAP executable PLUS one "
            "star database (D05/D20/D50/D80) in the same folder.",
    win_paths=(
        r"C:\Program Files\astap\astap.exe",
        r"C:\Program Files (x86)\astap\astap.exe",
        r"C:\astap\astap.exe",
    ),
    winget_id="",   # no winget package as of 2026
    win_download="https://www.hnsky.org/astap.htm  "
                 "(program installer https://www.hnsky.org/astap_setup.exe + ONE "
                 "star database D05/D20/D50/D80; default install C:\\Program Files\\astap)",
    mac_paths=(
        "/Applications/ASTAP.app/Contents/MacOS/astap",
        "/usr/local/opt/astap/astap",
        "/usr/local/bin/astap",
    ),
    mac_brew="",
    mac_download="https://www.hnsky.org/astap.htm",
    linux_paths=(
        "/usr/bin/astap",
        "/usr/local/bin/astap",
    ),
    linux_pkg="Download the .deb from https://www.hnsky.org/astap.htm (Debian/Ubuntu, GTK2/GTK3)",
    linux_download="https://www.hnsky.org/astap.htm",
)

TOOLS: tuple[ToolSpec, ...] = (SIRIL, GRAXPERT, STARNET2, EXIFTOOL, ASTAP)


# ── Detection ──────────────────────────────────────────────────────────────────

@dataclass
class ToolStatus:
    spec: ToolSpec
    found: bool = False
    source: str = ""             # "env", "known-path", "PATH"
    path: str = ""
    version: str = ""            # probed version, "" when not determinable
    weights_found: bool | None = None   # only for StarNet2
    weights_path: str = ""
    error: str = ""              # set when env var is set but binary is broken


def _per_os_paths(spec: ToolSpec) -> tuple[str, ...]:
    if _WINDOWS:
        return spec.win_paths
    if _MACOS:
        return spec.mac_paths
    return spec.linux_paths


def _probe_version(path: str, args: tuple[str, ...], *, enabled: bool = True) -> str:
    """Run the binary with `args` and return a short version line.

    Returns "" when probing is disabled (GUI binaries like ASTAP must never
    be executed here — any unknown flag opens their window) or when the
    launch fails / produces no output.
    """
    if not enabled:
        return ""
    try:
        result = subprocess.run(
            [path, *args], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=_PROBE_TIMEOUT
        )
        output = (result.stdout + result.stderr).strip()
    except (OSError, subprocess.SubprocessError):
        return ""
    # Take the first non-empty line, collapse whitespace — good enough for a report.
    for line in output.splitlines():
        line = line.strip()
        if line:
            return re.sub(r"\s+", " ", line)[:120]
    return ""


def _check_weights(spec: ToolSpec, status: ToolStatus) -> None:
    if not spec.env_var_weights:
        return
    env_path = os.environ.get(spec.env_var_weights, "").strip()
    if env_path:
        status.weights_found = os.path.isfile(env_path)
        status.weights_path = env_path
        return
    # Same folder as the binary — where StarNet2 ships the weights.
    if status.path:
        candidate = os.path.join(os.path.dirname(status.path), "StarNet2_weights.pt")
        status.weights_found = os.path.isfile(candidate)
        status.weights_path = candidate if status.weights_found else candidate


def detect_tool(spec: ToolSpec) -> ToolStatus:
    """Detect one tool: env var first, then known paths, then PATH."""
    status = ToolStatus(spec=spec)

    # (a) .env variable, if set: binary must exist AND be runnable.
    env_path = os.environ.get(spec.env_var, "").strip()
    if env_path:
        if os.path.isfile(env_path) or shutil.which(env_path):
            status.found = True
            status.source = "env"
            status.path = env_path
            status.version = _probe_version(env_path, spec.probe_args,
                                            enabled=spec.probe_version)
            _check_weights(spec, status)
            return status
        status.error = (
            f"{spec.env_var} is set to '{env_path}' but that file does not "
            "exist or is not a runnable binary. Fix the path in .env or "
            "comment the line out to let Muphrid auto-detect."
        )
        _check_weights(spec, status)
        return status

    # (b) well-known install locations for the current OS.
    for candidate in _per_os_paths(spec):
        if os.path.isfile(candidate):
            status.found = True
            status.source = "known-path"
            status.path = candidate
            status.version = _probe_version(candidate, spec.probe_args,
                                            enabled=spec.probe_version)
            _check_weights(spec, status)
            return status

    # (c) shutil.which() — anything on PATH.
    exe = os.path.basename(spec.win_paths[0]) if spec.win_paths else spec.name.lower()
    which_path = shutil.which(exe)
    if not which_path:
        # Also try a few common alternative binary names.
        for alt in _alternate_names(spec):
            which_path = shutil.which(alt)
            if which_path:
                break
    if which_path:
        status.found = True
        status.source = "PATH"
        status.path = which_path
        status.version = _probe_version(which_path, spec.probe_args,
                                        enabled=spec.probe_version)
        _check_weights(spec, status)
        return status

    _check_weights(spec, status)
    return status


def _alternate_names(spec: ToolSpec) -> tuple[str, ...]:
    if spec is SIRIL:
        return ("siril-cli", "siril")
    if spec is GRAXPERT:
        return ("graxpert", "GraXpert")
    if spec is STARNET2:
        return ("starnet2", "starnet++")
    if spec is EXIFTOOL:
        return ("exiftool", "exiftool(-k)")
    if spec is ASTAP:
        return ("astap", "astap.exe")
    return ()


def detect_all() -> list[ToolStatus]:
    return [detect_tool(spec) for spec in TOOLS]


# ── Install instructions ───────────────────────────────────────────────────────

def _install_lines(spec: ToolSpec, status: ToolStatus) -> list[str]:
    """Per-OS install instructions, Windows 11 first."""
    lines: list[str] = []

    if _WINDOWS:
        lines.append("  Windows 11:")
        if spec.winget_id:
            lines.append(f"    winget install -e --id {spec.winget_id}")
            lines.append("      (then reopen the terminal so PATH changes apply)")
        else:
            lines.append("    No winget package — download and run the installer:")
            lines.append(f"      {spec.win_download}")
        if spec is SIRIL:
            lines.append("    Then set in .env: SIRIL_BIN=C:/Program Files/Siril/bin/siril.exe")
        elif spec is GRAXPERT:
            lines.append("    Then set in .env: GRAXPERT_BIN=C:/Program Files/GraXpert/cli/GraXpert.exe")
            lines.append("    (adjust to your install folder; the CLI binary lives in 'cli')")
        elif spec is STARNET2:
            lines.append("    1. Unpack the zip, e.g. to C:/Tools/starnet2_windows/")
            lines.append("    2. Set in .env: STARNET_BIN=C:/Tools/starnet2_windows/starnet2.exe")
            lines.append("       STARNET_WEIGHTS=C:/Tools/starnet2_windows/StarNet2_weights.pt")
            lines.append("    Use forward slashes in .env paths (Windows accepts them).")
        elif spec is EXIFTOOL:
            lines.append("    If exiftool is still not found, set in .env: "
                         "EXIFTOOL_BIN=C:/path/to/exiftool.exe")
        elif spec is ASTAP:
            lines.append("    1. Download and run https://www.hnsky.org/astap_setup.exe")
            lines.append("       (installs to C:\\Program Files\\astap)")
            lines.append("    2. Download ONE star database from the same page and install it:")
            lines.append("       D05 (~470 MB, enough if your FOV >= 0.6 deg) or D80 (~1.25 GB, always fine)")
            lines.append("       Databases go into the same folder as astap.exe.")
            lines.append("    3. If Muphrid still doesn't find it, set in .env:")
            lines.append("       ASTAP_BIN=C:/Program Files/astap/astap.exe")
            lines.append("       Use forward slashes in .env paths (Windows accepts them).")
        if spec is not EXIFTOOL and spec.winget_id:
            pass
    else:
        lines.append("  macOS:")
        if spec.mac_brew:
            lines.append(f"    {spec.mac_brew}")
        else:
            lines.append(f"    Download: {spec.mac_download}")
        if spec is STARNET2:
            lines.append("    After download:")
            lines.append("      chmod +x /path/to/starnet2")
            lines.append("      xattr -d com.apple.quarantine /path/to/starnet2")
            lines.append("      codesign --force --sign - /path/to/starnet2")
            lines.append("    Then set STARNET_BIN and STARNET_WEIGHTS in .env")
        elif spec is GRAXPERT:
            lines.append("    Then set in .env: GRAXPERT_BIN=/Applications/GraXpert.app/Contents/MacOS/GraXpert")
        elif spec is SIRIL:
            lines.append("    Then set in .env: SIRIL_BIN=/Applications/Siril.app/Contents/MacOS/siril-cli")
        lines.append("  Linux:")
        if spec.linux_pkg:
            lines.append(f"    {spec.linux_pkg}")
        else:
            lines.append(f"    Download: {spec.linux_download}")

    return lines


# ── Report ─────────────────────────────────────────────────────────────────────

def _format_status(status: ToolStatus) -> str:
    spec = status.spec
    if status.found:
        src = {"env": ".env", "known-path": "known install path", "PATH": "PATH"}.get(
            status.source, status.source
        )
        line = f"[OK]   {spec.name}: FOUND at {display_path(status.path)} (via {src})"
        if status.version:
            line += f" — {status.version}"
        elif not spec.probe_version:
            line += " — version not available (the binary is not run during detection)"
        if spec.env_var_weights:
            if status.weights_found:
                line += f"\n         weights: {display_path(status.weights_path)}"
            else:
                line += "\n         [!!] weights file (StarNet2_weights.pt) NOT found — " \
                        f"set {spec.env_var_weights} in .env"
        return line

    lines = [f"[MISS] {spec.name}: NOT FOUND"]
    if status.error:
        lines.append(f"         {status.error}")
    lines.append(f"         Purpose: {spec.purpose}")
    lines.extend(_install_lines(spec, status))
    return "\n".join(lines)


def doctor_report() -> str:
    """Full status report for every external tool + per-OS install instructions."""
    statuses = detect_all()
    os_name = "Windows" if _WINDOWS else ("macOS" if _MACOS else "Linux")
    out = [f"Muphrid doctor — external tools check ({os_name})", "=" * 60, ""]
    for status in statuses:
        out.append(_format_status(status))
        out.append("")

    # Hardware section: what GPU/accelerator was detected and which executor
    # each AI tool will use. Decided at runtime by muphrid.hardware — the
    # same module every AI tool consults before invoking a binary.
    out.append("Hardware & AI executor check")
    out.append("-" * 60)
    try:
        out.extend(doctor_hardware_lines())
    except Exception as e:   # the doctor must never crash the app
        out.append(f"  Hardware detection failed: {e}")
    out.append("")

    missing = [s for s in statuses if not s.found and not s.spec.optional]
    if not missing:
        out.append("All required tools are installed.")
    else:
        out.append("To install the missing tools, run the commands above, then "
                   "re-run: uv run python -m muphrid.doctor")
    return "\n".join(out)


def all_ok(statuses: list[ToolStatus] | None = None) -> bool:
    statuses = statuses if statuses is not None else detect_all()
    for status in statuses:
        if status.spec.optional:
            continue
        if not status.found:
            return False
        if status.spec.env_var_weights and not status.weights_found:
            return False
    return True


def run_doctor() -> tuple[str, bool]:
    """Run the check and return (report_text, all_ok). Never raises."""
    try:
        report = doctor_report()
        ok = all_ok()
    except Exception as e:   # the doctor must never crash the app
        report = f"Muphrid doctor could not complete: {e}"
        ok = False
    return report, ok


if __name__ == "__main__":
    print(run_doctor()[0])
