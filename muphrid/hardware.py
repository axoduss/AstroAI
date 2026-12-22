# Muphrid - LLM agent for autonomous astrophotography post-processing
# Copyright (C) 2026 Micah Shanks
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""
hardware

Runtime hardware detection for every AI-accelerated tool Muphrid orchestrates.

Design rule (fixed by the project owner): at startup Muphrid must KNOW the
hardware it is running on and configure itself accordingly. If a compatible
GPU is present, tools use ML acceleration; otherwise they fall back to CPU.
This must never be a static choice: detection happens at runtime, results are
cached for the process lifetime, and every AI tool consults this module
before invoking an external binary.

What is detected
----------------
* CUDA GPUs      — via torch.cuda.is_available() when torch is importable.
* DirectML GPUs  — via torch_directml.device_count() when torch_directml is
                   importable (the Windows ONNX Runtime path GraXpert uses).
* Fallback       — when neither torch nor torch_directml can be imported
                   (common in minimal installs), the machine is treated as
                   CPU-only and a note is recorded.

What each tool gets
-------------------
* GraXpert denoising : GraXpert's bundled ONNX Runtime selects DirectML on
  Windows. On a machine with no compatible GPU that provider fails with
  "Unexpected error" (0x80004005). GraXpert exposes a supported CLI switch
  for this: `-gpu false` forces CPU inference (documented in the GraXpert
  README, "command-line arguments"). graxpert_gpu_enabled() therefore returns
  True only when a usable GPU was detected; noise_reduction passes the
  result straight to the CLI flag.
* GraXpert background extraction : the `background-extraction` subcommand of
  the GraXpert versions tested so far rejects `-gpu`/`-batch_size`; BGE runs
  on CPU inside GraXpert regardless, so no flag is passed and no gate exists.
* StarNet2 : a PyTorch-based binary. PyTorch falls back to CPU automatically
  when no accelerator is available, so StarNet2 always RUNS — but on a
  CPU-only machine it is slow. starnet_acceleration() reports the mode so
  doctor can display it and warnings can be logged.
* Siril / scikit-image / numpy tools : pure CPU, unaffected.

No tool is ever statically configured: callers ask this module at call time,
and the cache can be reset with reset_cache() (used by the doctor and tests).

Escape hatch: setting MUPHIRD_FORCE_CPU=1 in the environment forces the
CPU-only verdict regardless of what is detected (useful for debugging a
flaky GPU driver). It is read at detection time, not statically.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


# ── Detection result ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class HardwareInfo:
    """What Muphrid learned about the machine it is running on."""

    os_name: str                       # "Windows" | "macOS" | "Linux"
    cuda_available: bool = False       # NVIDIA CUDA usable via torch
    cuda_device_count: int = 0
    directml_available: bool = False   # torch_directml importable AND ≥1 device
    directml_device_count: int = 0
    torch_available: bool = False      # torch itself importable
    forced_cpu: bool = False           # MUPHIRD_FORCE_CPU=1 was set
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def gpu_available(self) -> bool:
        """True when any accelerator usable by the AI tools was detected."""
        if self.forced_cpu:
            return False
        return self.cuda_available or self.directml_available

    @property
    def gpu_kind(self) -> str:
        """Human-readable description of the detected accelerator."""
        if self.forced_cpu:
            return "CPU (forced via MUPHIRD_FORCE_CPU)"
        if self.cuda_available:
            n = self.cuda_device_count
            return f"CUDA ({n} device{'s' if n != 1 else ''})"
        if self.directml_available:
            n = self.directml_device_count
            return f"DirectML ({n} device{'s' if n != 1 else ''})"
        return "none detected (CPU only)"


_cache: HardwareInfo | None = None


def reset_cache() -> None:
    """Forget the cached detection. Next get_hardware_info() re-detects.

    Used by the doctor's re-check and by the test suite; harmless in
    production because detection is cheap and deterministic per process.
    """
    global _cache
    _cache = None


# ── Detection ──────────────────────────────────────────────────────────────────

def get_hardware_info() -> HardwareInfo:
    """Detect the machine's acceleration capabilities. Cached per process."""
    global _cache
    if _cache is not None:
        return _cache

    os_name = (
        "Windows" if sys.platform.startswith("win")
        else ("macOS" if sys.platform == "darwin" else "Linux")
    )
    forced = os.environ.get("MUPHIRD_FORCE_CPU", "").strip().lower() in ("1", "true", "yes")
    notes: list[str] = []

    cuda_available = False
    cuda_count = 0
    dml_available = False
    dml_count = 0
    torch_ok = False

    try:
        import torch  # type: ignore[import-untyped]

        torch_ok = True
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            cuda_count = int(torch.cuda.device_count())
        try:
            import torch_directml  # type: ignore[import-not-found]

            dml_count = int(torch_directml.device_count())
            dml_available = dml_count > 0
        except ImportError:
            notes.append(
                "torch_directml not installed — DirectML detection skipped "
                "(Windows GPU acceleration for PyTorch-based tools needs it)."
            )
        except Exception as e:  # pragma: no cover — defensive
            notes.append(f"DirectML probe failed: {e}")
    except ImportError:
        notes.append(
            "PyTorch is not importable in this environment — hardware "
            "probing limited; treating the machine as CPU-only for "
            "in-tool decisions."
        )
    except Exception as e:  # pragma: no cover — defensive
        notes.append(f"Hardware probe failed ({e}); assuming CPU-only.")

    if forced:
        notes.append(
            "MUPHIRD_FORCE_CPU=1 is set — all AI tools are pinned to CPU "
            "regardless of detected hardware."
        )

    _cache = HardwareInfo(
        os_name=os_name,
        cuda_available=cuda_available,
        cuda_device_count=cuda_count,
        directml_available=dml_available,
        directml_device_count=dml_count,
        torch_available=torch_ok,
        forced_cpu=forced,
        notes=tuple(notes),
    )

    logger.info(
        "Hardware detection: OS=%s, GPU=%s, torch=%s, cuda=%s, directml=%s",
        _cache.os_name,
        _cache.gpu_kind,
        _cache.torch_available,
        _cache.cuda_available,
        _cache.directml_available,
    )
    for note in _cache.notes:
        logger.info("Hardware note: %s", note)

    return _cache


# ── Per-tool decisions ─────────────────────────────────────────────────────────

def graxpert_gpu_enabled() -> bool:
    """Whether GraXpert's `-gpu` flag should be 'true' or 'false'.

    GraXpert's denoising runs ONNX Runtime, which selects DirectML on
    Windows; without a compatible GPU that provider fails hard
    (0x80004005 "Unexpected error"). Forcing `-gpu false` makes GraXpert
    use CPU inference instead, which always works (documented CLI switch).
    """
    enabled = get_hardware_info().gpu_available
    if not enabled:
        logger.info(
            "GraXpert: no compatible GPU detected — denoising will run on "
            "CPU (-gpu false). Slower, but avoids the DirectML/ONNX failure."
        )
    return enabled


def starnet_acceleration() -> str:
    """Acceleration mode StarNet2 will effectively use: 'GPU' or 'CPU'.

    StarNet2 is a PyTorch binary: PyTorch silently falls back to CPU when
    no accelerator is present, so StarNet2 always RUNS on a CPU-only
    machine — just much slower. We report the mode so the doctor and the
    tool warnings can inform the user instead of surprising them.
    """
    return "GPU" if get_hardware_info().gpu_available else "CPU"


# ── Doctor section ─────────────────────────────────────────────────────────────

def doctor_hardware_lines() -> list[str]:
    """Report lines describing the hardware and each AI tool's executor."""
    info = get_hardware_info()
    lines = [
        f"Hardware detected: OS {info.os_name}, GPU: {info.gpu_kind}",
        f"  PyTorch importable: {'yes' if info.torch_available else 'no'}",
    ]
    if info.cuda_available:
        lines.append(f"  CUDA devices: {info.cuda_device_count}")
    if info.directml_available:
        lines.append(f"  DirectML devices: {info.directml_device_count}")
    if info.torch_available and not info.cuda_available and not info.directml_available:
        lines.append(
            "  No CUDA or DirectML device usable — ONNX/DirectML-based "
            "inference would fail; AI tools are configured for CPU."
        )
    for note in info.notes:
        lines.append(f"  Note: {note}")

    lines.append("Executor per AI tool (decided at runtime, never static):")
    lines.append(
        f"  GraXpert denoising      : {'GPU' if graxpert_gpu_enabled() else 'CPU'} "
        "(-gpu flag passed to the GraXpert CLI)"
    )
    lines.append(
        "  GraXpert background-extr: CPU (the BGE subcommand runs on CPU "
        "inside GraXpert; it rejects -gpu on current versions)"
    )
    lines.append(
        f"  StarNet2                : {starnet_acceleration()} "
        + ("(PyTorch auto-fallback; slower without a GPU)"
           if starnet_acceleration() == "CPU" else "(PyTorch)")
    )
    return lines
