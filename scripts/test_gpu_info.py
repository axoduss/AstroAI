"""
Functional tests for the INFORMATIVE GPU inventory in muphrid.hardware.

Run from the project root:
    python scripts/test_gpu_info.py

Covers (subprocess / ctypes fully mocked, no real GPU needed):
  a) GPU inventory formatted with model / VRAM / driver.
  b) No GPU found → "nessuna GPU rilevata".
  c) GPU present but executor CPU → both lines shown correctly.
  d) Compatible GPU → executor GPU.
"""
from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, ".")

from muphrid import hardware
from muphrid.hardware import (
    HardwareInfo,
    gpu_inventory,
    hardware_summary,
    reset_cache,
)


def _patch_torch(cuda: bool, dml_count: int | None):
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


def _patch_inventory(entries: list[str]):
    """Patch the three low-level probes to fixed results."""
    return mock.patch.object(hardware, "_nvml_inventory", return_value=list(entries))


class GpuInfoTests(unittest.TestCase):
    def setUp(self):
        reset_cache()

    def tearDown(self):
        reset_cache()

    def test_a_inventory_formatted(self):
        with _patch_inventory(
            ["NVIDIA GeForce RTX 3060 — VRAM 12288 MiB — driver 537.58 — CUDA runtime 12.2"]
        ):
            inv = gpu_inventory()
        self.assertEqual(len(inv), 1)
        self.assertIn("NVIDIA GeForce RTX 3060", inv[0])
        self.assertIn("VRAM 12288 MiB", inv[0])
        self.assertIn("driver 537.58", inv[0])

    def test_b_no_gpu_detected(self):
        with _patch_inventory([]), \
             mock.patch.object(hardware, "_nvidia_smi_inventory", return_value=[]), \
             mock.patch.object(hardware, "_wmi_inventory", return_value=[]):
            inv = gpu_inventory()
            gpu_line, _ = hardware_summary()
        self.assertEqual(inv, [])
        self.assertIn("nessuna GPU rilevata", gpu_line)

    def test_c_gpu_present_executor_cpu(self):
        with _patch_inventory(["AMD Radeon RX 6600 — VRAM 8192 MiB — driver 31.0.1"]), \
             _patch_torch(cuda=False, dml_count=0), \
             mock.patch.dict("os.environ", {}, clear=False):
            gpu_line, exec_line = hardware_summary()
        self.assertIn("AMD Radeon RX 6600", gpu_line)
        self.assertIn("Executor AI: CPU", exec_line)
        self.assertIn("scheda rilevata ma nessun runtime", exec_line)

    def test_d_gpu_compatible_executor_gpu(self):
        with _patch_inventory(["NVIDIA GeForce RTX 4070 — VRAM 12288 MiB — driver 546.01"]), \
             _patch_torch(cuda=True, dml_count=None):
            _, exec_line = hardware_summary()
        self.assertIn("Executor AI: GPU", exec_line)
        self.assertIn("CUDA", exec_line)

    def test_e_reset_cache_clears_inventory(self):
        with _patch_inventory(["Scheda A"]):
            self.assertEqual(len(gpu_inventory()), 1)
        reset_cache()
        with _patch_inventory([]), \
             mock.patch.object(hardware, "_nvidia_smi_inventory", return_value=[]), \
             mock.patch.object(hardware, "_wmi_inventory", return_value=[]):
            self.assertEqual(gpu_inventory(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
