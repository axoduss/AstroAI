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
Gradio 6 async HITL interface for Muphrid.

Async-first design:
  - All event handlers are async generators
  - Graph built with AsyncSqliteSaver, initialized on app.load()
  - Settings applied reactively via .change() events
  - Error recovery in every handler — app never crashes
  - .queue() enabled for generator support and cancellation

Layout: two-panel (50/50) with chat on the left, gallery + activity log
on the right. Settings organized in tabs.

Usage:
    uv run python -m muphrid.gradio_app
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import aiosqlite
import gradio as gr
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Command

from muphrid.config import check_dependencies, load_settings, make_llm
from muphrid.graph.graph import build_graph
from muphrid.graph import review as review_ctl
from muphrid.graph.hitl import (
    set_autonomous,
    set_vlm_autonomous,
    set_vlm_retention_max,
    vlm_window_cap,
)
from muphrid.graph.content import text_content
from muphrid.graph.state import (
    ProcessingPhase,
    SessionContext,
    build_initial_message,
    make_empty_state,
)
from muphrid.tools.preprocess.ingest import ingest_dataset

from muphrid.catalog import (
    TARGET_CATALOG,
    POPULAR_TARGETS,
    coords_preview,
    suggest_target_from_dataset,
)

logger = logging.getLogger(__name__)


# ── "Sistema" tab: hardware + external tools status (sync, defensive) ────────


def _format_bytes(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if num < 1024.0:
            return f"{num:.1f} {unit}"
        num /= 1024.0
    return f"{num:.1f} PB"


def _hardware_lines() -> list[str]:
    """Detected hardware, one Markdown bullet per line. Never raises."""
    lines: list[str] = []
    try:
        from muphrid.hardware import get_hardware_info, reset_cache

        reset_cache()  # always fresh on refresh
        info = get_hardware_info()

        # CPU
        cpu_name = os.cpu_count() and f"{os.cpu_count()} vCPU" or "unknown"
        try:
            if sys.platform.startswith("linux") and os.path.exists("/proc/cpuinfo"):
                with open("/proc/cpuinfo", "r") as f:
                    for row in f:
                        if "model name" in row:
                            cpu_name = row.split(":", 1)[1].strip()
                            break
        except Exception:
            pass
        lines.append(f"- **CPU:** {cpu_name}")

        # RAM (psutil se presente → ctypes/GlobalMemoryStatusEx su Windows →
        # /proc/meminfo su Linux → "non rilevabile", mai crash)
        try:
            import psutil
            mem = psutil.virtual_memory()
            lines.append(f"- **RAM:** {_format_bytes(mem.total)} "
                         f"(in uso: {_format_bytes(mem.used)})")
        except Exception:
            try:
                if sys.platform.startswith("win"):
                    import ctypes
                    from ctypes import wintypes

                    class _MEMORYSTATUSEX(ctypes.Structure):
                        _fields_ = [
                            ("dwLength", wintypes.DWORD),
                            ("dwMemoryLoad", wintypes.DWORD),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                        ]

                    statex = _MEMORYSTATUSEX()
                    statex.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
                    if ctypes.windll.kernel32.GlobalMemoryStatusEx(
                            ctypes.byref(statex)):
                        lines.append(
                            f"- **RAM:** {_format_bytes(statex.ullTotalPhys)} "
                            f"(in uso: {_format_bytes(statex.ullTotalPhys - statex.ullAvailPhys)})")
                    else:
                        lines.append("- **RAM:** non rilevabile su questo sistema "
                                     "(GlobalMemoryStatusEx non disponibile)")
                elif sys.platform.startswith("linux") and os.path.exists("/proc/meminfo"):
                    with open("/proc/meminfo", "r") as f:
                        for row in f:
                            if row.startswith("MemTotal:"):
                                total_kb = int(row.split()[1])
                                lines.append(f"- **RAM:** {_format_bytes(total_kb * 1024)}")
                                break
                else:
                    lines.append("- **RAM:** non rilevabile su questo sistema")
            except Exception:
                lines.append("- **RAM:** non rilevabile su questo sistema")

        # GPU / accelerators
        lines.append(f"- **Sistema operativo:** {info.os_name}")
        try:
            from muphrid.hardware import hardware_summary
            gpu_line, exec_line = hardware_summary()
            lines.append(f"- **{gpu_line}**")
            if info.gpu_available:
                lines.append(f"- **{exec_line}** ✓")
            else:
                lines.append(f"- **{exec_line}** — tutti gli strumenti AI girano su CPU")
        except Exception:
            # Fallback: never let the informative line break the panel.
            if info.gpu_available:
                lines.append(f"- **GPU (acceleratore):** {info.gpu_kind} ✓")
            else:
                lines.append("- **GPU (acceleratore):** nessuna compatibile rilevata — "
                             "tutti gli strumenti AI girano su CPU")
        for note in info.notes:
            lines.append(f"- *Nota hardware: {note}*")
        if os.environ.get("MUPHIRD_FORCE_CPU"):
            lines.append("- *Modalità CPU forzata attiva (MUPHIRD_FORCE_CPU=1)*")
    except Exception as e:
        lines.append(f"- ⚠ Rilevamento hardware non riuscito: {e}")
    return lines


def _external_tools_lines() -> list[str]:
    """External binaries status (doctor detection), one Markdown bullet each."""
    lines: list[str] = []
    try:
        from muphrid.doctor import detect_all, display_path
        for status in detect_all():
            name = status.spec.name
            if status.found:
                version = f" — {status.version}" if status.version else ""
                if not version and not status.spec.probe_version:
                    version = " — versione non disponibile (il file non viene eseguito durante la rilevazione)"
                lines.append(f"- ✅ **{name}** trovato: `{display_path(status.path)}`{version}")
            else:
                lines.append(f"- ❌ **{name}** NON trovato "
                             f"(imposta `{status.spec.env_var}` nel file .env o installa lo strumento)")
    except Exception as e:
        lines.append(f"- ⚠ Verifica strumenti esterni non riuscita: {e}")
    return lines


def _ai_executor_lines() -> list[str]:
    """Per-tool executor + effective settings, decided at runtime."""
    lines: list[str] = ["### Impostazioni effettive per gli strumenti AI",
                        "*(decise al runtime dal rilevamento hardware — mai statiche)*", ""]
    try:
        from muphrid.hardware import (
            get_hardware_info,
            graxpert_gpu_enabled,
            starnet_acceleration,
        )
        info = get_hardware_info()
        gpu_on = graxpert_gpu_enabled()
        exec_graxpert = "GPU (DirectML/CUDA)" if gpu_on else "CPU (-gpu false)"
        lines.append(f"- **GraXpert — denoise:** {exec_graxpert}"
                     + ("" if gpu_on else " — senza GPU compatibile l'ONNX/DirectML "
                       "andrebbe in errore, quindi forza la CPU"))
        lines.append("- **GraXpert — gradient extraction (BGE):** CPU "
                     "(il sotto-comando di GraXpert gira su CPU internamente)")
        sn = starnet_acceleration()
        if sn == "GPU":
            lines.append("- **StarNet2 (rimozione stelle):** GPU (PyTorch)")
        else:
            lines.append("- **StarNet2 (rimozione stelle):** CPU — funziona, "
                         "ma è sensibilmente più lento senza GPU")
        lines.append("- **Siril e strumenti interni (numpy/scikit-image):** CPU "
                     "(non richiedono GPU)")
        if info.gpu_available:
            lines.append(f"- **Riepilogo:** GPU in uso ({info.gpu_kind})")
        else:
            lines.append("- **Riepilogo:** nessuna GPU compatibile — tutti gli strumenti "
                         "AI configurati su CPU. Nessun tool richiede una GPU per partire.")
    except Exception as e:
        lines.append(f"- ⚠ Calcolo impostazioni effettive non riuscito: {e}")
    return lines


def _system_report_md() -> str:
    parts = ["## Hardware rilevato", ""]
    parts += _hardware_lines()
    parts += ["", "## Strumenti esterni rilevati", ""]
    parts += _external_tools_lines()
    parts += ["", ""] + _ai_executor_lines()
    return "\n".join(parts)


# ── Config loaders (sync, pure functions) ────────────────────────────────────


def _load_hitl_defaults() -> dict:
    """Read hitl_config.toml for initial checkbox values."""
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib # type: ignore[no-redef]

    config_path = Path(__file__).resolve().parent.parent / "hitl_config.toml"
    if config_path.exists():
        with open(config_path, "rb") as f:
            return tomllib.load(f)
    return {}


def _load_equipment_defaults() -> dict:
    """Read equipment.toml for initial widget values."""
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib # type: ignore[no-redef]

    config_path = Path(__file__).resolve().parent.parent / "equipment.toml"
    if config_path.exists():
        with open(config_path, "rb") as f:
            return tomllib.load(f)
    return {}


def _load_processing_defaults() -> dict:
    """Read defaults from processing.toml, with env var overrides for CI/runtime control."""
    from muphrid.config import _pcfg
    per_phase = _pcfg("limits", "per_phase") or {}
    return {
        "llm_model": os.environ.get("LLM_MODEL", "") or _pcfg("model", "default", "moonshotai/Kimi-K2.6"),
        "recursion_limit": int(os.environ.get("RECURSION_LIMIT", "") or _pcfg("limits", "recursion_limit", 200)),
        "max_tools_per_phase": int(os.environ.get("MAX_TOOLS_PER_PHASE", "") or _pcfg("limits", "max_tools_per_phase", 30)),
        "max_consecutive_same_tool": int(os.environ.get("MAX_CONSECUTIVE_SAME_TOOL", "") or _pcfg("limits", "max_consecutive_same_tool", 3)),
        "max_autonomous_nudges": int(os.environ.get("MAX_AUTONOMOUS_NUDGES", "") or _pcfg("limits", "max_autonomous_nudges", 2)),
        "max_silent_hitl_tools": int(os.environ.get("MAX_SILENT_HITL_TOOLS", "") or _pcfg("limits", "max_silent_hitl_tools", 3)),
        "max_tools_ingest": int(os.environ.get("MAX_TOOLS_INGEST", "") or per_phase.get("ingest", 5)),
        "max_tools_calibration": int(os.environ.get("MAX_TOOLS_CALIBRATION", "") or per_phase.get("calibration", 10)),
        "max_tools_registration": int(os.environ.get("MAX_TOOLS_REGISTRATION", "") or per_phase.get("registration", 5)),
        "max_tools_analysis": int(os.environ.get("MAX_TOOLS_ANALYSIS", "") or per_phase.get("analysis", 5)),
        "max_tools_stacking": int(os.environ.get("MAX_TOOLS_STACKING", "") or per_phase.get("stacking", 10)),
        "max_tools_linear": int(os.environ.get("MAX_TOOLS_LINEAR", "") or per_phase.get("linear", 20)),
        "max_tools_stretch": int(os.environ.get("MAX_TOOLS_STRETCH", "") or per_phase.get("stretch", 25)),
        "max_tools_nonlinear": int(os.environ.get("MAX_TOOLS_NONLINEAR", "") or per_phase.get("nonlinear", 25)),
        "max_tools_export": int(os.environ.get("MAX_TOOLS_EXPORT", "") or per_phase.get("export", 5)),
        "cleanup_previous_runs": _pcfg("behavior", "cleanup_previous_runs", True),
        "prune_phase_analysis": _pcfg("behavior", "prune_phase_analysis", True),
    }


def _first(v):
    """Normalize a Gradio 6 event payload to a plain string.

    Gradio 6 can deliver Dropdown/Textbox event values as a list-wrapped
    payload (["M42"], ["custom text"], or even [0]) instead of the bare
    string Gradio 4 sent — its preprocess pass-through keeps such shapes
    unchanged (verified empirically: preprocess(['M42']) -> ['M42']).
    Handlers written for strings then crash with AttributeError
    ('list' object has no attribute 'strip' / 'lower'). Unwrap list/tuple
    payloads to their first element, map None to "", and coerce the rest
    to str.
    """
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        v = v[0] if v else ""
        if v is None:
            return ""
    if isinstance(v, str):
        return v
    return str(v)


def _make_thread_id(target: str) -> str:
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = _first(target).lower().replace(" ", "-")[:30]
    return f"run-{slug}-{ts}"


# ── Async resource lifecycle ─────────────────────────────────────────────────
_GRAPH = None
_DEPENDENCY_ERROR: str | None = None

async def _init_async_resources():
    """Build the LangGraph with AsyncSqliteSaver. Called once on app.load()."""
    global _GRAPH, _DEPENDENCY_ERROR
    if _GRAPH is not None:
        return

    # Check external dependencies (Siril, GraXpert, StarNet, ExifTool) early
    # so users see actionable errors on launch, not mid-pipeline.
    try:
        check_dependencies(load_settings())
    except Exception as e:
        _DEPENDENCY_ERROR = str(e)
        logger.error(f"Dependency check failed: {e}")
        # Doctor: even when the strict check raises, give the user the full
        # picture — what is installed, what is missing, and how to install it
        # on their OS (Windows 11 instructions first).
        try:
            from muphrid.doctor import run_doctor
            report, _ok = run_doctor()
            logger.error("\n" + report)
            _DEPENDENCY_ERROR = f"{_DEPENDENCY_ERROR}\n\n{report}"
        except Exception:
            logger.warning("Doctor report could not be generated.")

    # Verify the checkpoint DB is intact before LangGraph starts using it.
    # Without this, a corrupt SQLite file (caused by a previously killed
    # process, two Gradio instances writing concurrently, or a disk hiccup)
    # surfaces as a cryptic "database disk image is malformed" stack trace
    # mid-stream, after the user has already started a session and lost
    # in-flight work. Catching it here lets us either fail loud at launch
    # or, when LANGGRAPH_AUTO_RECOVER_DB is set, attempt the recovery
    # routine (see scripts/recover_checkpoint_db.py — quarantines the
    # broken file and rebuilds a clean one from readable rows).
    _check_checkpoint_db_integrity("checkpoints.db")

    serde = JsonPlusSerializer(
        allowed_msgpack_modules=[("muphrid.graph.state", "ProcessingPhase")]
    )
    conn = await aiosqlite.connect("checkpoints.db")
    checkpointer = AsyncSqliteSaver(conn=conn, serde=serde)
    await checkpointer.setup()
    _GRAPH = build_graph(checkpointer=checkpointer)
    logger.info("Async resources initialized: graph + AsyncSqliteSaver")

    # Prune stale threads from the checkpoint DB: AsyncSqliteSaver writes a
    # full-state checkpoint per super-step and never compacts, so the DB
    # grows forever across sessions (each session gets a fresh thread_id).
    # Done AFTER the graph is built, with the just-initialized checkpointer
    # protected; best-effort — never blocks startup if it fails.
    try:
        from muphrid.sessions import prune_checkpoint_threads
        prune_status = prune_checkpoint_threads(
            db_path="checkpoints.db", keep=10, vacuum=True,
        )
        if not prune_status.get("ok"):
            logger.warning(
                "Pulizia checkpoint DB non riuscita (avvio comunque): %s",
                prune_status.get("error"),
            )
    except Exception as e:  # pragma: no cover - defensive, never block startup
        logger.warning("Pulizia checkpoint DB saltata (avvio comunque): %s", e)


def _check_checkpoint_db_integrity(db_path: str) -> None:
    """
    Run SQLite's PRAGMA integrity_check before LangGraph opens the DB.

    On corruption: log a clear, actionable error and set _DEPENDENCY_ERROR
    so start_session refuses to begin a run that would crash anyway.
    Recovery is a separate, deliberate action (see scripts/recover_checkpoint_db.py).
    Auto-recovery is intentionally NOT enabled by default — silently
    rebuilding the DB out from under a running process can mask real disk
    issues and lose context the user might want to inspect first.
    """
    import sqlite3
    from pathlib import Path

    global _DEPENDENCY_ERROR
    p = Path(db_path)
    if not p.exists():
        # Fresh install — AsyncSqliteSaver.setup() will create it. Nothing to check.
        return
    try:
        conn = sqlite3.connect(str(p))
        try:
            result = conn.execute("PRAGMA integrity_check").fetchall()
        finally:
            conn.close()
    except sqlite3.DatabaseError as e:
        msg = (
            f"checkpoint DB at {p} is unreadable ({e}). "
            f"Quarantine the file and start fresh, or run "
            f"`python scripts/recover_checkpoint_db.py` to attempt recovery."
        )
        logger.error(msg)
        _DEPENDENCY_ERROR = (_DEPENDENCY_ERROR + "\n\n" if _DEPENDENCY_ERROR else "") + msg
        return

    ok = result == [("ok",)]
    if not ok:
        n_issues = len(result)
        sample = "; ".join(str(r[0])[:120] for r in result[:3])
        msg = (
            f"checkpoint DB at {p} reports {n_issues} integrity issue(s) — "
            f"first: {sample}. The database is corrupted and LangGraph will "
            f"crash mid-stream when it tries to write. Quarantine the file "
            f"(rename to checkpoints.db.corrupt-<ts>) and let LangGraph "
            f"create a fresh DB on next launch, or run "
            f"`python scripts/recover_checkpoint_db.py` to extract readable "
            f"checkpoints into a new DB before starting any session. "
            f"Common causes: a previous Python process killed mid-write, "
            f"two Gradio instances writing concurrently to the same file, "
            f"or a disk-level fault."
        )
        logger.error(msg)
        _DEPENDENCY_ERROR = (_DEPENDENCY_ERROR + "\n\n" if _DEPENDENCY_ERROR else "") + msg


# ── FITS preview conversion (sync utility) ───────────────────────────────────


def _convert_fits_to_preview(
    image_paths: list[str],
    working_dir: str,
    is_linear: bool,
) -> list[str]:
    """
    Convert FITS paths to displayable JPG previews. Non-FITS pass through.

    `is_linear` MUST be derived from `state.metadata.image_space`, the
    authoritative render-state contract — NOT from the diagnostic
    `metrics.is_linear_estimate` heuristic. The caller is responsible
    for refusing to render when image_space is missing/invalid; this
    helper takes a strict bool and assumes the caller has resolved it.
    See state.Metadata.image_space and CLAUDE.md.
    """
    from muphrid.tools.utility.generate_preview import generate_preview

    preview_paths = []
    for img in image_paths:
        p = Path(img)
        if p.suffix.lower() in (".fit", ".fits", ".fts"):
            preview_dir = Path(working_dir) / "previews"
            render_mode = "linear_autostretch" if is_linear else "display_faithful"
            expected = preview_dir / f"preview_{p.stem}_{render_mode}.jpg"
            if expected.exists():
                preview_paths.append(str(expected))
            else:
                try:
                    result = generate_preview(
                        working_dir=working_dir,
                        fits_path=str(p),
                        format="jpg",
                        quality=95,
                        auto_stretch_linear=is_linear,
                    )
                    preview_paths.append(result["preview_path"])
                except Exception as e:
                    logger.warning(f"Preview generation failed for {p.name}: {e}")
        else:
            preview_paths.append(img)
    return preview_paths


def _resolve_image_space(saved_values: dict) -> str:
    """
    Read the authoritative image_space from a checkpoint snapshot. Refuses
    on missing/invalid — every writer of paths.current_image must also
    write metadata.image_space (enforced by registry._assert_image_space_writers).
    A snapshot without image_space cannot be rendered faithfully. See
    CLAUDE.md (no-fallbacks-for-authoritative-state).
    """
    metadata = saved_values.get("metadata") or {}
    image_space = metadata.get("image_space")
    if image_space not in ("linear", "display"):
        raise RuntimeError(
            "Cannot resolve image_space from checkpoint snapshot "
            f"(got {image_space!r}). The render-state contract requires "
            "metadata.image_space to be 'linear' or 'display' so preview "
            "generation and export choose the correct autostretch / source "
            "profile path. This snapshot predates the image_space field — "
            "restart from a fresh session."
        )
    return image_space


def _working_dir_from_variants(variants: list[dict], fallback: str = "") -> str:
    """Return a usable working directory from explicit state or variant paths."""
    if fallback:
        return fallback
    for v in variants:
        if not isinstance(v, dict):
            continue
        fp = v.get("file_path")
        if fp:
            return str(Path(fp).parent)
    return ""


def _variant_gallery_items(
    variants: list[dict],
    working_dir: str,
    is_linear: bool,
    *,
    prefix: str = "",
) -> list[tuple]:
    """Build Gradio gallery entries for variant dicts."""
    if not variants:
        return []
    wd = _working_dir_from_variants(variants, working_dir)
    if not wd:
        return []

    paths = [v.get("file_path") for v in variants if isinstance(v, dict) and v.get("file_path")]
    if not paths:
        return []

    try:
        preview_paths = _convert_fits_to_preview(paths, wd, is_linear)
    except Exception as e:
        logger.warning(f"Variant preview generation failed: {e}")
        return []

    items: list[tuple] = []
    path_idx = 0
    for v in variants:
        if not isinstance(v, dict) or not v.get("file_path"):
            continue
        if path_idx >= len(preview_paths):
            break
        preview = preview_paths[path_idx]
        path_idx += 1
        if not Path(preview).exists():
            continue
        vid = v.get("id", "?")
        label = v.get("label", "")
        caption = f"{vid} — {label}" if label else str(vid)
        if prefix:
            caption = f"{prefix}{caption}"
        items.append((preview, caption))
    return items


def _proposal_variants(proposal: list[dict]) -> list[dict]:
    """Extract Variant dicts from HITL proposal entries."""
    out: list[dict] = []
    for entry in proposal or []:
        if not isinstance(entry, dict):
            continue
        variant = entry.get("variant")
        if isinstance(variant, dict):
            out.append(variant)
    return out


def _proposal_from_review_session(
    review_session: dict | None,
    variant_pool: list[dict],
) -> list[dict]:
    """Resolve ReviewSession proposal candidates into UI proposal entries."""
    if not review_ctl.review_is_open(review_session):
        return []
    artifact = (review_session or {}).get("proposal", {}) or {}
    candidates = artifact.get("candidates", []) or []
    pool_by_id = {
        v.get("id"): v for v in variant_pool or []
        if isinstance(v, dict) and v.get("id")
    }
    resolved: list[dict] = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        vid = candidate.get("variant_id")
        variant = pool_by_id.get(vid)
        if variant is None:
            continue
        resolved.append({
            "variant": variant,
            "rationale": candidate.get("rationale", ""),
            "presented_at": candidate.get("presented_at", ""),
            "recommendation": artifact.get("recommendation"),
            "tradeoffs": artifact.get("tradeoffs", []),
            "metric_highlights": artifact.get("metric_highlights", {}),
            "proposal_rationale": artifact.get("rationale", ""),
        })
    return resolved


def _msg_text(content) -> str:
    """Normalize a LangChain message content to plain text.

    Providers differ: Ollama returns str, OpenAI may return a list of
    content blocks ([{'type': 'text', 'text': ...}]). Calling .strip()
    directly on a list crashes the UI (AttributeError), so every chat-side
    consumer must go through this helper.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                texts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                texts.append(block)
        return "\n".join(texts) if texts else ""
    return str(content)


def _append_chat_once(chat_messages: list[dict], role: str, content) -> None:
    """Append a chat message unless it is an immediate duplicate."""
    text = _msg_text(content).strip()
    if not text:
        return
    for m in reversed(chat_messages[-8:]):
        if (m.get("role") == role and not m.get("metadata")
                and _msg_text(m.get("content")).strip() == text):
            return
    chat_messages.append({"role": role, "content": text})


def _proposal_rationale_summary(proposal: list[dict]) -> str:
    """Fallback chat summary when a proposal has rationale but no agent text."""
    if not proposal:
        return ""
    lines = ["**Agent-presented candidate rationale:**"]
    for entry in proposal:
        if not isinstance(entry, dict):
            continue
        variant = entry.get("variant") or {}
        if not isinstance(variant, dict):
            continue
        vid = variant.get("id", "?")
        label = variant.get("label", "")
        rationale = (entry.get("rationale", "") or "").strip()
        recommendation = entry.get("recommendation")
        heading = f"- **{vid}**"
        if label:
            heading += f" — {label}"
        if recommendation == vid:
            heading += " (recommended)"
        if rationale:
            heading += f": {rationale}"
        lines.append(heading)
    return "\n".join(lines) if len(lines) > 1 else ""

# ── Conversazione: blocchi "lavoro" stile Claude Code / Codex ────────────────

_TOOL_LABELS: dict[str, str] = {
    "remove_gradient": "Rimozione gradiente",
    "color_calibrate": "Calibrazione colore",
    "remove_green_noise": "Rimozione rumore verde",
    "noise_reduction": "Riduzione rumore",
    "deconvolution": "Deconvoluzione",
    "stretch_image": "Stretch",
    "star_removal": "Rimozione stelle",
    "curves_adjust": "Curve",
    "local_contrast_enhance": "Contrasto locale",
    "saturation_adjust": "Saturazione",
    "star_restoration": "Ripristino stelle",
    "create_mask": "Creazione maschera",
    "reduce_stars": "Riduzione stelle",
    "multiscale_process": "Sharpening multiscala",
    "export_final": "Export finale",
    "present_images": "Presentazione immagini",
    "present_for_review": "Presentazione candidati",
    "advance_phase": "Avanzamento fase",
    "resolve_target": "Risoluzione target",
    "build_masters": "Creazione master",
    "analyze_frames": "Analisi frame",
    "analyze_image": "Analisi immagine",
    "analyze_star_population": "Analisi stelle",
    "plate_solve": "Plate solving",
    "compare_images": "Confronto immagini",
    "commit_variant": "Commit variante",
    "rewind_phase": "Ritorno a fase precedente",
}


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _fmt_dur(seconds: float) -> str:
    if seconds < 1:
        return "<1 s"
    m, s = divmod(int(round(seconds)), 60)
    return f"{m} min {s} s" if m else f"{s} s"


def _tool_label(name: str) -> str:
    return _TOOL_LABELS.get(name, name)


def _tool_failed(msg: ToolMessage) -> bool:
    """Errore 'hard' (status=error) o 'soft' (JSON con status/error)."""
    if getattr(msg, "status", "success") == "error":
        return True
    try:
        data = json.loads(text_content(msg.content))
    except (json.JSONDecodeError, TypeError, ValueError):
        return False
    return isinstance(data, dict) and (
        data.get("status") == "error" or bool(data.get("error"))
    )


class WorkTracker:
    """Raggruppa le tool call consecutive in un unico messaggio comprimibile."""

    def __init__(self, chat_messages: list[dict]):
        self.chat = chat_messages
        self.msg: dict | None = None
        self.t0 = 0.0
        self.steps: list[tuple[str, bool, float]] = []
        self.pending: dict[str, tuple[str, float]] = {}

    def _open(self) -> None:
        self.t0 = time.monotonic()
        self.steps, self.pending = [], {}
        self.msg = {
            "role": "assistant",
            "content": "⏳ …",
            "metadata": {"title": f"{datetime.now():%H:%M} · Al lavoro…",
                         "status": "pending"},
        }
        self.chat.append(self.msg)

    def tool_started(self, tc: dict) -> None:
        if self.msg is None:
            self._open()
        key = tc.get("id") or f"{tc.get('name', '?')}-{len(self.pending)}"
        self.pending[key] = (tc.get("name", "?"), time.monotonic())
        self._render()

    def tool_done(self, msg: ToolMessage) -> None:
        if self.msg is None:          # es. ToolMessage arrivato dopo una ripresa
            self._open()
        key = getattr(msg, "tool_call_id", None)
        name, t = self.pending.pop(key, (msg.name or "?", time.monotonic()))
        self.steps.append((name, not _tool_failed(msg), time.monotonic() - t))
        self._render()

    def _render(self, closing: bool = False) -> None:
        lines = [f"{'✅' if ok else '❌'} {_tool_label(n)} ({_fmt_dur(d)})"
                 for n, ok, d in self.steps]
        icon = "⏸" if closing else "⏳"
        lines += [f"{icon} {_tool_label(n)}…" for n, _ in self.pending.values()]
        self.msg["content"] = "\n".join(lines) or "⏳ …"

    def close(self) -> None:
        if self.msg is None:
            return
        self._render(closing=True)
        elapsed = time.monotonic() - self.t0
        n = len(self.steps)
        errs = sum(1 for _, ok, _ in self.steps if not ok)
        title = (f"{datetime.now():%H:%M} · Ha lavorato per {_fmt_dur(elapsed)}"
                 f" — {n} azion{'e' if n == 1 else 'i'}")
        if errs:
            title += f" ({errs} con errore)"
        self.msg["metadata"] = {"title": title, "status": "done"}
        self.msg = None



# ── Stream chunk parsing (sync, defensive) ───────────────────────────────────
def _parse_stream_chunks(
    chunk: dict,
    chat_messages: list[dict],
    activity_log: list[dict],
    gallery_images: list[tuple],
    pool_gallery_images: list[tuple],
    variant_pool: list[dict],
    proposal: list[dict],
    working_dir: str,
    is_linear: bool,
    in_review: bool = False,
    tracker: "WorkTracker | None" = None,
) -> tuple[dict | None, bool]:
    """
    Parse a single stream chunk (stream_mode="updates") and update the UI lists.

    Returns (interrupt_payload_or_None, updated_in_review).
    Agent text always goes to chat; technical detail goes to the activity log

    The variant_pool and proposal lists are mutated in place from any state
    updates carried in this chunk. That gives the UI a live view of the
    pool growing while the agent runs, even in autonomous phases where no
    HITL interrupt fires. The bottom pool filmstrip mirrors this workbench
    history; the main gallery stays reserved for presented review candidates
    and explicit present_images context.

    Defensive: handles None values, non-dict updates, unexpected chunk formats.
    """
    if "__interrupt__" in chunk:
        return chunk["__interrupt__"][0].value, in_review

    for node_name, update in chunk.items():
        if node_name == "__interrupt__":
            continue
        if not isinstance(update, dict):
            continue

        if "review_session" in update:
            review_session = update.get("review_session")
            if review_ctl.review_is_open(review_session):
                in_review = True
                resolved = _proposal_from_review_session(review_session, variant_pool)
                if resolved:
                    proposal.clear()
                    proposal.extend(resolved)
            elif review_session and review_session.get("status") == "closed":
                in_review = False

        # Live pool/proposal updates — autonomous-mode visibility.
        # Without these, variant_pool_state and proposal_state are only
        # refreshed at HITL gates (from interrupt_payload), so a user
        # running a phase autonomously sees nothing until they stop. With
        # them, the panels update each chunk, the same way chat and
        # activity log do.
        if "variant_pool" in update:
            new_pool = update.get("variant_pool")
            if isinstance(new_pool, list):
                # Replace semantics — variant_pool reducer is plain replace
                # (the upstream variant_snapshot computes the full new list),
                # so mirror that here and rebuild the pool filmstrip.
                variant_pool.clear()
                variant_pool.extend(new_pool)

                # Auto-refresh the bottom workbench filmstrip from the pool.
                # The main review gallery is reserved for agent-presented
                # candidates/context; raw pool history stays observational.
                pool_gallery_images.clear()
                if new_pool:
                    pool_gallery_images.extend(
                        _variant_gallery_items(new_pool, working_dir, is_linear)
                    )

        messages = update.get("messages", [])
        for msg in messages:
            if isinstance(msg, AIMessage):
                agent_text = text_content(msg.content).strip()
                if agent_text:
                    if tracker:
                        tracker.close()
                    _append_chat_once(chat_messages, "assistant", agent_text)
                for tc in msg.tool_calls or []:
                    if tracker:
                        tracker.tool_started(tc)
                    args_str = json.dumps(tc.get("args", {}), indent=2, default=str)
                    activity_log.append({
                        "role": "assistant",
                        "content": f"**{tc['name']}**",
                        "metadata": {"title": f"{_ts()} · Tool call: {tc['name']}", "log": args_str},
                    })
                usage = getattr(msg, "usage_metadata", None)
                if usage:
                    activity_log.append({
                        "role": "assistant",
                        "content": f"in {usage.get('input_tokens')} · out {usage.get('output_tokens')} · tot {usage.get('total_tokens')}",
                        "metadata": {"title": f"{_ts()} · LLM usage"},
                    })

            elif isinstance(msg, ToolMessage):
                if tracker:
                    tracker.tool_done(msg)
                result_text = text_content(msg.content)

                if msg.name == "present_images":
                    try:
                        result = json.loads(result_text)
                        if result.get("status") == "presented":
                            title = result.get("title", "")
                            description = result.get("description", "")
                            images = result.get("images", [])
                            paths = [img["path"] for img in images]
                            labels = [img.get("label", f"Image {i+1}") for i, img in enumerate(images)]
                            preview_paths = _convert_fits_to_preview(paths, working_dir, is_linear)
                            if gallery_images is None:
                                gallery_images = []
                            gallery_images.clear()
                            for path, label in zip(preview_paths, labels):
                                if Path(path).exists():
                                    gallery_images.append((path, label))
                            if description:
                                if tracker:
                                    tracker.close()
                                chat_messages.append({
                                    "role": "assistant",
                                    "content": f"**{title}**\n\n{description}" if title else description,
                                })
                    except (json.JSONDecodeError, KeyError):
                        pass

                # Announce export paths in chat as soon as export_final completes,
                # so the human knows where the finished pipeline wrote its outputs.
                # Without this they'd have to dig through the activity log or the
                # filesystem to find the result.
                elif msg.name == "export_final":
                    try:
                        result = json.loads(result_text)
                        files = result.get("exported_files", [])
                        if files:
                            if tracker:
                                tracker.close()
                            if result.get("tentative"):
                                lines = ["**Export staged for final review:**", ""]
                            else:
                                lines = ["**Pipeline complete — output files written:**", ""]
                            for f in files:
                                size_mb = f.get("file_size_mb", "?")
                                fmt = f.get("format", "?")
                                profile = f.get("icc_profile", "?")
                                path = f.get("path", "?")
                                lines.append(f"- `{path}`")
                                lines.append(f" *{fmt} · {profile} · {size_mb} MB*")
                            chat_messages.append({
                                "role": "assistant",
                                "content": "\n".join(lines),
                            })
                    except (json.JSONDecodeError, KeyError):
                        pass

                display_text = result_text[:5000] + "..." if len(result_text) > 5000 else result_text
                activity_log.append({
                    "role": "assistant",
                    "content": f"{'❌ ' if _tool_failed(msg) else ''}**{msg.name}** result",
                    "metadata": {"title": f"{_ts()} · Result: {msg.name}", "log": display_text},
                })

            elif isinstance(msg, HumanMessage):
                kwargs = msg.additional_kwargs or {}
                text = text_content(msg.content)
                if kwargs.get("is_nudge"):
                    kind = "Nudge"
                elif kwargs.get("is_hitl_prompt"):
                    kind = "Prompt HITL"
                elif text.startswith(("HUMAN APPROVED", "Approved")):
                    kind = "Approvazione registrata"
                else:
                    kind = "Messaggio di sistema"
                activity_log.append({
                    "role": "assistant",
                    "content": f"**{kind}**",
                    "metadata": {"title": f"{_ts()} · {kind}", "log": text[:3000]},
                })

        new_phase = update.get("phase")
        if new_phase is not None:
            if tracker:
                tracker.close()
            phase_name = new_phase.value if isinstance(new_phase, ProcessingPhase) else str(new_phase)
            chat_messages.append({
                "role": "assistant",
                "content": f"--- Phase: **{phase_name.upper()}** ---",
            })

    return None, in_review


# ── Core streaming handler (async generator) ────────────────────────────────


async def _stream_graph(
    graph,
    config: dict,
    stream_input,
    chat_messages: list[dict],
    activity_log: list[dict],
    gallery_images: list[tuple],
    pool_gallery_images: list[tuple],
    variant_pool: list[dict],
    proposal: list[dict],
    working_dir: str,
    is_linear: bool,
):
    """
    Core async streaming loop. Yields
    (chat, activity, review_gallery, pool_gallery, pool, proposal).

    Two distinct UI surfaces populated from the HITL payload:
      * variant_pool — passive history (every variant produced this segment)
      * proposal — agent's curation (only what was passed to
                       present_for_review). Approve buttons attach here.

    The proposal is replaced fresh from each HITL payload. The pool can also
    update outside HITL as a live workbench/observability surface.
    """
    interrupt_payload = None
    in_review = False

    # Snapshot gallery content before streaming so we can detect whether
    # present_images updated it during this round.
    gallery_before_stream = list(gallery_images)
    tracker = WorkTracker(chat_messages)
    try:
        async for chunk in graph.astream(stream_input, config=config, stream_mode="updates"):
            result, in_review = _parse_stream_chunks(
                chunk, chat_messages, activity_log, gallery_images, pool_gallery_images,
                variant_pool, proposal, working_dir, is_linear, in_review,
                tracker=tracker,
            )
            if result is not None:
                interrupt_payload = result
            yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal
    finally:
        tracker.close()
    if interrupt_payload is None:
        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal

    # After stream ends, handle any interrupt payload for UI display
    if interrupt_payload is not None:
        title = interrupt_payload.get("title", "Review")
        images = interrupt_payload.get("images", [])
        agent_text = (interrupt_payload.get("agent_text", "") or "").strip()

        # Refresh both panels from the payload. Backend already cleared
        # them on phase advance / variant approval, so each new gate
        # starts with the right state.
        variant_pool = list(interrupt_payload.get("variant_pool", []) or [])
        proposal = list(interrupt_payload.get("proposal", []) or [])
        approval_allowed = bool(interrupt_payload.get("approval_allowed", True))
        review_state = interrupt_payload.get("review_state", "ready")

        pool_gallery_images.clear()
        pool_gallery_images.extend(
            _variant_gallery_items(variant_pool, working_dir, is_linear)
        )

        # Keep the gallery in sync with the variant panel. If the agent
        # called present_images during this stream, its curated comparison
        # set (which may include reference images like the original) takes
        # precedence. Otherwise, populate the gallery directly from the
        # variant pool so the viewer matches the Approve buttons below.
        # This covers the silent-reexecution / backstop case where the
        # agent never narrated or presented images.
        gallery_refreshed = (gallery_images != gallery_before_stream)

        # Resumed sessions originating from a CLI run never went through
        # _register_session, so working_dir falls back to "" in the UI
        # state. The variant entries themselves carry full FITS paths
        # whose parent directory IS the working_dir, so derive it from
        # there as a fallback for preview generation.
        if not working_dir and variant_pool:
            for v in variant_pool:
                fp = v.get("file_path")
                if fp:
                    working_dir = str(Path(fp).parent)
                    break
        if not working_dir and images:
            for img in images:
                if img:
                    working_dir = str(Path(img).parent)
                    break

        # Main review gallery population + canonical labeling.
        #
        # Two invariants we hold here:
        # (1) Every agent-presented variant in the approve panel has a
        # gallery preview. Raw pool entries are shown only in the bottom
        # workbench filmstrip.
        # (2) Every gallery entry whose source matches a variant has the
        # variant id visible in its caption. The Approve button shows
        # the variant id (e.g. "stretch_image_v1"), so the gallery caption
        # has to start with the same id. The agent's descriptive label
        # (e.g. "GHS D3 SP0.15") is preserved when it provided one via
        # present_images — we just prefix it with the id.
        review_variants = _proposal_variants(proposal)
        if review_variants and working_dir:
            # Compute predicted preview paths for every variant once and
            # build a lookup: preview_path → (variant_id, variant_label).
            # Reusing this map below avoids the cost of re-converting and
            # gives both the merge logic AND the caption normalizer a
            # single source of truth for "this preview belongs to that
            # variant". _convert_fits_to_preview is idempotent — it
            # generates JPGs once and returns cached paths thereafter,
            # so calling it here is cheap even when previews already exist.
            variant_paths = [v["file_path"] for v in review_variants if v.get("file_path")]
            preview_paths = (
                _convert_fits_to_preview(variant_paths, working_dir, is_linear)
                if variant_paths else []
            )
            variant_info_by_preview: dict[str, tuple[str, str]] = {}
            for v, p in zip(review_variants, preview_paths):
                if Path(p).exists():
                    variant_info_by_preview[str(p)] = (
                        v.get("id", "?"),
                        v.get("label", ""),
                    )

            # Existing-gallery lookup (ignore non-tuple entries defensively).
            existing_preview_paths = {
                str(entry[0]) for entry in gallery_images
                if isinstance(entry, (tuple, list)) and entry
            }

            if not gallery_refreshed:
                # Case A: present_images was NOT called this stream — replace
                # gallery wholesale from variant_pool with canonical captions.
                gallery_images.clear()
                for v, p in zip(review_variants, preview_paths):
                    if Path(p).exists():
                        gallery_images.append((p, f"{v['id']} — {v.get('label', '')}"))
            else:
                # Case B/C: present_images WAS called. Two passes:
                # 1) Append any variant whose preview isn't already shown.
                # 2) Normalize captions: any existing gallery entry whose
                # path matches a known variant gets the id prefixed,
                # preserving the agent's descriptive label.
                for v, p in zip(review_variants, preview_paths):
                    if Path(p).exists() and str(p) not in existing_preview_paths:
                        gallery_images.append(
                            (p, f"{v['id']} — {v.get('label', '')}")
                        )
                # Caption normalization pass — runs over the FULL gallery
                # (both pre-existing and just-appended entries) so every
                # variant-backed preview is consistently labeled.
                for i, entry in enumerate(gallery_images):
                    if not (isinstance(entry, (tuple, list)) and len(entry) >= 2):
                        continue
                    path, current_caption = entry[0], entry[1]
                    info = variant_info_by_preview.get(str(path))
                    if info is None:
                        # Not a variant preview — agent's reference image
                        # (e.g. the linear-stage original); leave caption alone.
                        continue
                    vid, vlabel = info
                    # If the caption already begins with the variant id,
                    # we're done. Otherwise, preserve the agent's chosen
                    # descriptive label by prefixing it with the id.
                    caption_str = str(current_caption or "")
                    if caption_str.startswith(vid):
                        continue
                    if caption_str and caption_str != vlabel:
                        # Agent supplied a meaningful descriptive label —
                        # keep it, just identify which variant it is.
                        new_caption = f"{vid}: {caption_str}"
                    else:
                        # No agent label or it's redundant with the variant
                        # label — fall back to the canonical id+label form.
                        new_caption = f"{vid} — {vlabel}"
                    gallery_images[i] = (path, new_caption)
        elif images and working_dir and not gallery_images:
            # No variants but the interrupt payload had images (older flow
            # or non-variant HITL gate). Show those.
            preview_paths = _convert_fits_to_preview(images, working_dir, is_linear)
            if gallery_images is None:
                gallery_images = []
            for i, p in enumerate(preview_paths):
                if Path(p).exists():
                    gallery_images.append((p, f"Variant {i + 1}"))

        # Show HITL review prompt in chat. Agent text is first-class in
        # collaboration mode; if the model only provided rationale through
        # present_for_review, surface that rationale conversationally too.
        if agent_text:
            _append_chat_once(chat_messages, "assistant", agent_text)
        elif proposal:
            _append_chat_once(
                chat_messages,
                "assistant",
                _proposal_rationale_summary(proposal),
            )

        if interrupt_payload.get("type") == "disk_full":
            footer = (
                f"**{title}** — system halted.\n\n"
                f"---\n"
                f"*Free disk on this volume and send any message to resume. "
                f"The disk check re-runs on resume; if space is still "
                f"short, the run halts again with an updated tally.*"
            )
        elif review_state == "needs_curation":
            footer = (
                f"**{title}** — agent needs to select candidates.\n\n"
                f"---\n"
                f"*The pool filmstrip below is visible for inspection, but "
                f"nothing is approvable yet. Ask the agent what to compare, "
                f"or tell it to present the candidate(s) it recommends.*"
            )
        elif proposal and approval_allowed:
            footer = (
                f"**{title}** — {len(proposal)} candidate"
                f"{'s' if len(proposal) != 1 else ''} presented for review.\n\n"
                f"---\n"
                f"*Click a presented candidate image to select it, then approve "
                f"to commit and advance. The agent's recommendation is advisory; "
                f"you can approve any presented candidate or send feedback to iterate.*"
            )
        else:
            footer = (
                f"**{title}** — awaiting your review.\n\n"
                f"---\n"
                f"*No variants in the pool yet — send feedback to guide the agent.*"
            )

        # flag_dataset_issue and similar agent-initiated interrupts carry no
        # review_state; make their pause unmissable so the user knows the
        # run is waiting and that a typed reply is what resumes it.
        if interrupt_payload.get("type") == "flag_dataset_issue":
            footer = (
                f"**{title}** — the agent flagged a dataset issue and is "
                f"paused.\n\n"
                f"---\n"
                f"*Reply in this chat: your message is sent to the agent as "
                f"its next input (keep going, skip the step, abandon the "
                f"dataset...). Until you reply, nothing else will run.*"
            )

        chat_messages.append({"role": "assistant", "content": footer})

        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal


async def _recover_active_hitl_ui(
    config: dict,
    state: dict,
    chat_messages: list[dict],
    gallery_images: list[tuple],
    pool_gallery_images: list[tuple],
    variant_pool: list[dict],
    proposal: list[dict],
    *,
    message: str,
) -> bool:
    """
    Re-render a paused HITL gate after a streaming failure or timeout.

    If the graph already reached interrupt(), the checkpoint has enough state
    for the UI to recover without consuming the human response slot.
    """
    if not config:
        return False

    try:
        snapshot = await _GRAPH.aget_state(config)
        saved_values = snapshot.values if snapshot else {}
    except Exception as e:
        logger.warning(f"HITL recovery state read failed: {e}")
        return False

    # Any pending interrupt counts as an active HITL pause — not just
    # review_session gates. flag_dataset_issue pauses the graph without
    # creating a review_session; without this check the recovery path
    # returned False for such pauses and the UI lost the gate.
    if not (
        review_ctl.review_is_open(saved_values.get("review_session"))
        or review_ctl.snapshot_has_pending_interrupt(snapshot)
    ):
        return False

    saved_pool = list(saved_values.get("variant_pool", []) or [])
    saved_proposal = _proposal_from_review_session(
        saved_values.get("review_session"), saved_pool
    )

    variant_pool.clear()
    variant_pool.extend(saved_pool)
    proposal.clear()
    proposal.extend(saved_proposal)

    wd = state.get("working_dir") or (
        saved_values.get("dataset", {}).get("working_dir", "")
        if isinstance(saved_values.get("dataset"), dict) else ""
    )
    if not wd and saved_pool:
        first_path = saved_pool[0].get("file_path") if isinstance(saved_pool[0], dict) else None
        if first_path:
            wd = str(Path(first_path).parent)
    # State authority: read image_space directly. Refuse if missing/invalid
    # — preview rendering must agree with the artifact at paths.current_image.
    try:
        image_space = _resolve_image_space(saved_values)
    except RuntimeError as e:
        logger.warning(f"HITL recovery preview generation skipped: {e}")
        chat_messages.append({"role": "assistant", "content": message})
        return True
    is_linear = (image_space == "linear")

    if wd:
        try:
            pool_gallery_images.clear()
            pool_gallery_images.extend(_variant_gallery_items(saved_pool, wd, is_linear))
            gallery_images.clear()
            gallery_images.extend(
                _variant_gallery_items(_proposal_variants(saved_proposal), wd, is_linear)
            )
            state["working_dir"] = wd
            state["is_linear"] = is_linear
            state["image_space"] = image_space
        except Exception as e:
            logger.warning(f"HITL recovery preview generation failed: {e}")

    chat_messages.append({"role": "assistant", "content": message})
    return True


# ── Event handlers (async generators, direct binding) ────────────────────────


async def start_session(
    dataset_path: str,
    target_name: str,
    bortle: int | None,
    sqm: float | None,
    remove_stars: str,
    notes: str,
    pixel_size: float | None,
    sensor_type: str | None,
    focal_length: float | None,
    state: dict,
):
    """Start a new processing session. Async generator — yields UI updates."""
    # Gradio 6 may deliver Textbox/Dropdown values as list-wrapped payloads;
    # normalize every string-typed input before use.
    dataset_path = _first(dataset_path)
    target_name = _first(target_name)
    remove_stars = _first(remove_stars)
    notes = _first(notes) if notes is not None else ""
    if sensor_type is not None:
        sensor_type = _first(sensor_type)
    chat_messages: list[dict] = []
    activity_log: list[dict] = []
    gallery_images: list[tuple] = []
    pool_gallery_images: list[tuple] = []
    variant_pool: list[dict] = []
    proposal: list[dict] = []

    if not dataset_path or not target_name:
        chat_messages.append({"role": "assistant", "content": "Please provide both a dataset path and target name."})
        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state
        return

    # Block session start if dependencies are missing (checked at app startup)
    if _DEPENDENCY_ERROR:
        chat_messages.append({
            "role": "assistant",
            "content": f"**Cannot start — missing dependencies.**\n\n{_DEPENDENCY_ERROR}",
        })
        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state
        return
    
    err = _llm_preflight()
    if err:
        chat_messages.append({"role": "assistant", "content": err})
        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state
        return

    # Parse remove_stars dropdown value
    if remove_stars == "yes":
        rs = True
    elif remove_stars == "no":
        rs = False
    else:
        rs = None

    thread_id = _make_thread_id(target_name)
    chat_messages.append({"role": "assistant", "content": f"Starting session **{thread_id}**\n\nIngesting dataset from `{dataset_path}`..."})
    yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state

    try:
        # Equipment values from the UI are passed through to ingest_dataset
        # as override kwargs. ingest writes them straight into
        # state.dataset.acquisition_meta — state is the canonical contract
        # downstream tools read; no env-var side channel.
        #
        # Siril's per-app config (Markesteijn pass count for X-Trans
        # demosaic) is set once at app boot via configure_siril_for_equipment
        # — pass the same sensor_type when the user changes it via the UI.
        if sensor_type:
            from muphrid.config import configure_siril_for_equipment
            configure_siril_for_equipment(sensor_type_override=sensor_type)

        # Ingest dataset
        ingest_result = ingest_dataset.invoke({
            "root_directory": dataset_path,
            "thread_id": thread_id,
            "override_focal_length_mm": float(focal_length) if focal_length and focal_length > 0 else None,
            "override_pixel_size_um": float(pixel_size) if pixel_size and pixel_size > 0 else None,
            "override_sensor_type": sensor_type or None,
        })

        # Build session context
        session = SessionContext(
            target_name=target_name,
            bortle=bortle if bortle and bortle > 0 else None,
            sqm_reading=sqm if sqm and sqm > 0 else None,
            remove_stars=rs,
            notes=notes if notes else None,
        )

        # Build initial state
        dataset = ingest_result["dataset"]
        initial_state = make_empty_state(dataset=dataset, session=session)
        initial_state["messages"] = [
            HumanMessage(content=build_initial_message(
                dataset=dataset,
                session=session,
                ingest_summary=ingest_result.get("summary", {}),
            ))
        ]

        working_dir = dataset.get("working_dir", "")

        # Build config
        config = {"configurable": {"thread_id": thread_id}}
        recursion_limit = int(os.environ.get("RECURSION_LIMIT", "200"))
        if recursion_limit > 0:
            config["recursion_limit"] = recursion_limit

        # Update session state
        state = {
            "thread_id": thread_id,
            "config": config,
            "working_dir": working_dir,
            "is_linear": True,
        }

        # Display ingest results
        warnings = ingest_result.get("warnings", [])
        if warnings:
            warn_text = "\n".join(f"- {w}" for w in warnings)
            chat_messages.append({"role": "assistant", "content": f"Ingest warnings:\n{warn_text}"})

        files = dataset.get("files", {})
        chat_messages.append({
            "role": "assistant",
            "content": (
                f"Dataset ingested: {len(files.get('lights', []))} lights, "
                f"{len(files.get('darks', []))} darks, "
                f"{len(files.get('flats', []))} flats, "
                f"{len(files.get('biases', []))} biases\n\n"
                f"Processing **{target_name}**..."
            ),
        })

        # Save settings snapshot and register session for resume diff detection
        _save_settings_snapshot(working_dir)
        _register_session(thread_id, working_dir)

        # Log model and provider at pipeline start
        model = os.environ.get("LLM_MODEL", "unknown")
        provider = os.environ.get("LLM_PROVIDER", "unknown")
        logger.info(f"Pipeline starting: model={model}, provider={provider}, thread={thread_id}")

        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state

        # Stream the graph
        async for chat_msgs, act_log, gal_imgs, pool_gal_imgs, vpool, vprop in _stream_graph(
            _GRAPH, config, initial_state,
            chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal,
            working_dir, state.get("is_linear", True),
        ):
            yield chat_msgs, act_log, gal_imgs, pool_gal_imgs, vpool, vprop, state

    except Exception as e:
        logger.exception(f"Session error: {e}")
        recovered = await _recover_active_hitl_ui(
            state.get("config") or {}, state, chat_messages, gallery_images,
            pool_gallery_images, variant_pool, proposal,
            message=(
                f"Streaming stopped before the current turn completed: `{e}`\n\n"
                "If the graph reached an HITL pause, the review state has "
                "been restored below."
            ),
        )
        if not recovered:
            chat_messages.append({"role": "assistant", "content": f"Error: {e}"})
        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state


async def send_message(
    user_text: str,
    chat_messages: list[dict],
    activity_log: list[dict],
    gallery_images: list[tuple],
    pool_gallery_images: list[tuple],
    variant_pool: list[dict],
    proposal: list[dict],
    state: dict,
):
    """
    Handle a user feedback message during a HITL gate — resume the graph
    with the typed text as the interrupt response.

    Failure modes that this function explicitly handles instead of silently
    dropping (see Issue #71 for the regression that motivated each):

      * Empty / whitespace-only submit: surface a toast so the user knows
        the click registered. Without this, users typing into a placeholder-
        empty textbox saw the box clear with no chat-history echo and no
        warning, indistinguishable from a successful send.
      * No active session yet: append a chat message naming the missing
        prerequisite. Same rationale — silent drop is worse than a noisy
        guard rail.
      * Streaming exception: catch and append the error to chat so the
        human sees what went wrong and the textbox isn't permanently
        disabled.

    Note on Gradio 6 Chatbot/Textbox interaction: chat_messages is the
    same list object across the streaming yields — _stream_graph mutates
    it in place via _parse_stream_chunks. The user message we append on
    line ~? therefore survives all subsequent yields; if you ever see the
    user message disappear, look for accidental list reassignment.
    """
    # Gradio 6 Gallery.preprocess(None) returns None for empty gallery.
    if gallery_images is None:
        gallery_images = []
    if pool_gallery_images is None:
        pool_gallery_images = []
    if variant_pool is None:
        variant_pool = []
    if proposal is None:
        proposal = []
    if chat_messages is None:
        chat_messages = []

    user_text = _first(user_text)
    if not user_text or not user_text.strip():
        # Surface as a Gradio Warning toast — visible feedback that the
        # submit fired, rather than silently clearing the textbox. Use
        # gr.skip() for msg_input so we don't disturb whatever the user
        # has actually typed (spaces, partial draft, etc).
        gr.Warning("Type something before sending.", duration=3)
        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state, gr.skip()
        return

    config = state.get("config")
    working_dir = state.get("working_dir", "")
    is_linear = state.get("is_linear", True)

    if not config:
        chat_messages.append({
            "role": "assistant",
            "content": "No active session. Start a new session or resume one first.",
        })
        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state, gr.skip()
        return

    # Echo the user's message FIRST and clear the textbox in the SAME yield.
    # This is the only point where we want msg_input to be overwritten —
    # after this we use gr.skip() so background streaming yields don't
    # clobber whatever the user starts typing next. (Bug we hit: lots of
    # streaming chunks each yield an empty string for msg_input, which
    # erases keystrokes mid-typing as the agent processes the previous
    # turn in the background.)
    chat_messages.append({"role": "user", "content": user_text})
    yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state, ""
    
    try:
        snap = await _GRAPH.aget_state(config)
        gate_open = review_ctl.review_is_open((snap.values or {}).get("review_session"))
    except Exception:
        snap = None
        gate_open = True
    # Any pending interrupt() is resumeable — not just explicit review gates.
    # flag_dataset_issue fires interrupt() directly from inside the tool and
    # never creates a review_session, so gating on review_is_open() alone
    # misclassifies its pause as "no gate": the app falls back to
    # update_state + astream(None), which RE-EXECUTES the interrupted tool
    # node instead of resuming it. The tool re-logs and re-interrupts, the
    # human's typed feedback never reaches the agent, and no LLM call ever
    # happens (observed 2026-12-28: flag_dataset_issue warnings repeating at
    # each feedback submit with zero httpx traffic to Ollama).
    pending_interrupt = review_ctl.snapshot_has_pending_interrupt(snap)
    if pending_interrupt or gate_open:
        stream_input = Command(resume=review_ctl.feedback_resume_event(user_text))
    else:
        await _GRAPH.aupdate_state(config, {"messages": [HumanMessage(content=user_text)]})
        stream_input = None
    
    

    try:
        async for chat_msgs, act_log, gal_imgs, pool_gal_imgs, vpool, vprop in _stream_graph(
            _GRAPH, config, stream_input,
            chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal,
            working_dir, is_linear,
        ):
            # gr.skip() means "leave msg_input alone" — the textbox is
            # already empty from the echo yield above; the user may have
            # started typing their next message while we stream.
            yield chat_msgs, act_log, gal_imgs, pool_gal_imgs, vpool, vprop, state, gr.skip()
    except Exception as e:
        logger.exception(f"Send message error: {e}")
        recovered = await _recover_active_hitl_ui(
            config, state, chat_messages, gallery_images, pool_gallery_images,
            variant_pool, proposal,
            message=(
                f"Model streaming stopped before the HITL turn completed: `{e}`\n\n"
                "The active review state was restored from the checkpoint. "
                "You can approve a presented candidate or send feedback again."
            ),
        )
        if not recovered:
            chat_messages.append({"role": "assistant", "content": f"Error during streaming: {e}"})
        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state, gr.skip()


async def approve_variant_action(
    variant_id: str,
    variant_label: str,
    rationale: str,
    chat_messages: list[dict],
    activity_log: list[dict],
    gallery_images: list[tuple],
    pool_gallery_images: list[tuple],
    variant_pool: list[dict],
    proposal: list[dict],
    state: dict,
):
    """
    Handle a variant Approve button click — resume the graph with a typed
    ReviewHumanEvent that names the chosen variant and carries the proposal
    panel's optional approval note as the human's rationale.

    The backend's hitl_check applies the event, calls promote_variant to
    move the chosen variant's file to current_image, and clears the pool.
    """
    if gallery_images is None:
        gallery_images = []
    if pool_gallery_images is None:
        pool_gallery_images = []
    if variant_pool is None:
        variant_pool = []
    if proposal is None:
        proposal = []

    config = state.get("config")
    working_dir = state.get("working_dir", "")
    is_linear = state.get("is_linear", True)

    if not config:
        chat_messages.append({"role": "assistant", "content": "No active session."})
        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state, gr.skip()
        return

    # Echo the human's choice into chat for the audit trail
    if rationale.strip():
        chat_messages.append({
            "role": "user",
            "content": f"Approving **{variant_id}** ({variant_label}) — {rationale.strip()}",
        })
    else:
        chat_messages.append({
            "role": "user",
            "content": f"Approving **{variant_id}** ({variant_label}).",
        })
    # Clear the approval note HERE (the rationale is now consumed/echoed).
    # Subsequent yields use gr.skip() to avoid clobbering any new note the
    # user starts typing while the graph resumes.
    yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state, ""

    try:
        async for chat_msgs, act_log, gal_imgs, pool_gal_imgs, vpool, vprop in _stream_graph(
            _GRAPH,
            config,
            Command(resume=review_ctl.approval_resume_event(
                variant_id, rationale.strip()
            )),
            chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal,
            working_dir, is_linear,
        ):
            yield chat_msgs, act_log, gal_imgs, pool_gal_imgs, vpool, vprop, state, gr.skip()
    except Exception as e:
        logger.exception(f"Variant approve error: {e}")
        recovered = await _recover_active_hitl_ui(
            config, state, chat_messages, gallery_images, pool_gallery_images,
            variant_pool, proposal,
            message=(
                f"Approval hit an error before the gate closed: `{e}`\n\n"
                "The active review state was restored from the checkpoint. "
                "You can approve again or send feedback."
            ),
        )
        if not recovered:
            chat_messages.append({"role": "assistant", "content": f"Error: {e}"})
        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state, gr.skip()


def _proposal_choice_options(proposal: list[dict]) -> list[tuple[str, str]]:
    """Build stable dropdown choices for presented candidates."""
    choices: list[tuple[str, str]] = []
    for entry in proposal or []:
        if not isinstance(entry, dict):
            continue
        variant = entry.get("variant")
        if not isinstance(variant, dict):
            continue
        vid = variant.get("id")
        if not vid:
            continue
        label = variant.get("label", "")
        display = f"{vid} — {label}" if label else str(vid)
        choices.append((display, str(vid)))
    return choices


def _caption_selects_variant(caption: str, variant_id: str) -> bool:
    """True when a gallery caption clearly identifies a proposal variant."""
    caption = (caption or "").strip()
    if not caption:
        return False
    return (
        caption == variant_id
        or caption.startswith(f"{variant_id} ")
        or caption.startswith(f"{variant_id} —")
        or caption.startswith(f"{variant_id}:")
    )


def _proposal_candidate_from_gallery_selection(
    proposal: list[dict],
    gallery_images: list[tuple],
    evt: gr.SelectData | None,
) -> str | None:
    """Map a clicked review-gallery image to an approvable proposal id."""
    if evt is None:
        return None

    # Gradio Gallery.select reports a 0-based index for the clicked item.
    # Be defensive: some components return tuple-ish indices for grid cells.
    raw_index = getattr(evt, "index", None)
    if isinstance(raw_index, (tuple, list)) and raw_index:
        raw_index = raw_index[0]
    if not isinstance(raw_index, int):
        return None
    if raw_index < 0 or raw_index >= len(gallery_images or []):
        return None

    item = gallery_images[raw_index]
    if not isinstance(item, (tuple, list)) or len(item) < 2:
        return None
    caption = str(item[1] or "")

    for entry in proposal or []:
        variant = entry.get("variant") if isinstance(entry, dict) else None
        if not isinstance(variant, dict):
            continue
        variant_id = variant.get("id")
        if variant_id and _caption_selects_variant(caption, str(variant_id)):
            return str(variant_id)
    return None


def select_candidate_from_gallery(
    proposal: list[dict],
    gallery_images: list[tuple],
    streaming: bool,
    evt: gr.SelectData,
):
    """Select the clicked proposal candidate in the stable approval dropdown."""
    if streaming:
        return gr.skip()
    variant_id = _proposal_candidate_from_gallery_selection(
        proposal, gallery_images, evt
    )
    if variant_id is None:
        return gr.skip()
    return gr.update(value=variant_id)


def update_approval_controls(proposal: list[dict], streaming: bool):
    """
    Keep approval controls stable outside @gr.render.

    Gradio dynamic render functions can redraw their component tree when state
    changes. Event handlers attached to components inside that tree may become
    stale on the client. The approval action is a state transition, so it uses
    fixed top-level controls that are only updated from proposal_state.
    """
    choices = _proposal_choice_options(proposal)
    enabled = bool(choices) and not bool(streaming)
    value = choices[0][1] if choices else None
    return (
        gr.update(choices=choices, value=value, interactive=enabled),
        gr.update(value="", interactive=enabled),
        gr.update(interactive=enabled),
    )


async def approve_selected_variant_action(
    variant_id: str | None,
    rationale: str,
    chat_messages: list[dict],
    activity_log: list[dict],
    gallery_images: list[tuple],
    pool_gallery_images: list[tuple],
    variant_pool: list[dict],
    proposal: list[dict],
    state: dict,
):
    """Approve the candidate selected in the stable Proposal controls."""
    variant_id = _first(variant_id) or None
    rationale = _first(rationale)
    if not variant_id:
        gr.Warning("Select a presented candidate to approve.", duration=3)
        yield (
            chat_messages, activity_log, gallery_images, pool_gallery_images,
            variant_pool, proposal, state, gr.skip(),
        )
        return

    variant_label = ""
    for entry in proposal or []:
        variant = entry.get("variant") if isinstance(entry, dict) else None
        if isinstance(variant, dict) and variant.get("id") == variant_id:
            variant_label = str(variant.get("label", ""))
            break

    async for result in approve_variant_action(
        variant_id, variant_label, rationale,
        chat_messages, activity_log, gallery_images, pool_gallery_images,
        variant_pool, proposal, state,
    ):
        yield result



def stop_session(chat_messages: list[dict], state: dict):
    """Interrompe lo stream in corso. Gli eventi vengono annullati via `cancels`;
    qui si sistema solo la UI e si prepara la ripresa."""
    if chat_messages is None:
        chat_messages = []
    state = state or {}
    thread_id = state.get("thread_id") or ""

    # Chiude l'eventuale blocco "Al lavoro…" rimasto in stato pending
    for m in chat_messages:
        md = m.get("metadata") if isinstance(m, dict) else None
        if isinstance(md, dict) and md.get("status") == "pending":
            md["status"] = "done"
            md["title"] = f"{datetime.now():%H:%M} · Interrotto dall'utente"

    if thread_id:
        text = (
            f"⏹ **Elaborazione interrotta.**\n\n"
            f"Per riprendere apri **⟲ Riprendi sessione**: il Thread ID "
            f"`{thread_id}` è già precompilato, premi **Resume**."
        )
    else:
        text = "⏹ **Elaborazione interrotta** prima che la sessione fosse creata."
    chat_messages.append({"role": "assistant", "content": text})

    sessions = _list_previous_sessions()
    known = [s[0] for s in sessions]
    dd_value = thread_id if thread_id in known else None
    return (
        chat_messages,
        False,                                   # is_streaming_state -> sblocca la UI
        thread_id if dd_value else "",           # resume_id
        gr.update(choices=sessions, value=dd_value),
        _session_status_text(sessions),
    )


# ── Sessioni precedenti (elenco thread da checkpoints.db) ────────────────────


def _list_previous_sessions(db_path: str = "checkpoints.db") -> list:
    """
    Read thread_ids from the LangGraph checkpoints table, most recent first.

    Direct read-only sqlite3 access, fully synchronous and self-contained:
    any problem (DB missing, empty, no checkpoints table, corrupted file)
    returns an empty list — never raises, never crashes the app.
    """
    import sqlite3
    from pathlib import Path

    p = Path(db_path)
    if not p.exists():
        logger.info("Sessioni precedenti: DB checkpoints non trovato (%s)", db_path)
        return []
    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT thread_id, MAX(rowid) AS last_row "
                "FROM checkpoints GROUP BY thread_id "
                "ORDER BY last_row DESC"
            ).fetchall()
        finally:
            conn.close()
    except sqlite3.DatabaseError as e:
        logger.error("Sessioni precedenti: DB non leggibile (%s): %s", db_path, e)
        return []
    threads = [r[0] for r in rows if r[0]]
    logger.info("Sessioni precedenti: %d thread trovati", len(threads))
    return [(t, t) for t in threads]


def _session_status_text(choices) -> str:
    n = len(choices or [])
    if n == 0:
        return "Nessuna sessione trovata nel DB checkpoints."
    return f"{n} session{'e trovata' if n == 1 else 'i trovate'} nel DB checkpoints."


def _on_session_selected(v):
    """Precompile the Thread ID textbox when a previous session is picked."""
    return _first(v) or ""


def _refresh_sessions():
    """Reload the sessions list: returns (dropdown_update, status_text)."""
    sessions = _list_previous_sessions()
    return (
        gr.update(choices=sessions, value=None),
        _session_status_text(sessions),
    )


async def resume_session(
    resume_id: str,
    chat_messages: list[dict],
    activity_log: list[dict],
    gallery_images: list[tuple],
    pool_gallery_images: list[tuple],
    variant_pool: list[dict],
    proposal: list[dict],
    state: dict,
):
    """Resume a session from an existing checkpoint."""
    resume_id = _first(resume_id)
    if gallery_images is None:
        gallery_images = []
    if pool_gallery_images is None:
        pool_gallery_images = []
    if variant_pool is None:
        variant_pool = []
    if proposal is None:
        proposal = []
    if not resume_id.strip():
        # Don't clear UI state for the validation-error case — preserve
        # whatever was on screen so the user keeps their context.
        chat_messages.append({"role": "assistant", "content": "Please enter a thread ID to resume."})
        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state
        return
    
    err = _llm_preflight()
    if err:
        chat_messages.append({"role": "assistant", "content": err})
        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state
        return

    # Clear UI state from any prior session in this Gradio process before
    # streaming the resumed thread. The chat / activity log / gallery /
    # variant pool are session-scoped client state, not graph state — they
    # don't get reset by LangGraph when a different thread is resumed, so
    # without this you'd see stale messages from whatever session ran
    # earlier in the same Gradio process. Mutate in place so the Gradio
    # State bindings see the updated lists.
    chat_messages.clear()
    activity_log.clear()
    gallery_images.clear()
    pool_gallery_images.clear()
    variant_pool.clear()
    proposal.clear()

    config = {"configurable": {"thread_id": resume_id}}
    recursion_limit = int(os.environ.get("RECURSION_LIMIT", "200"))
    if recursion_limit > 0:
        config["recursion_limit"] = recursion_limit

    # Recover the run's working directory from the sessions index so
    # downstream consumers (preview generation, FITS lookups, audit
    # report writes) have the right path. Falls back to empty if the
    # session was never registered (e.g. CLI run that didn't go through
    # _register_session); the graph state's dataset.working_dir is the
    # source of truth and will be present after the first super-step.
    resumed_working_dir = _lookup_session_dir(resume_id) or ""

    state = {
        "thread_id": resume_id,
        "config": config,
        "working_dir": resumed_working_dir,
        "is_linear": True,
    }

    chat_messages.append({"role": "assistant", "content": f"Resuming session **{resume_id}**..."})
    yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state

    # Active-HITL-aware resume. Inspect the saved state BEFORE streaming.
    # If the run was paused at a review_session gate, do NOT
    # send a Command(resume=...) value into the graph — any value would
    # be treated as the human's response to the pending interrupt and
    # silently consume the gate. Instead, re-render the gate UI from saved
    # state so the human can take real action; send_message carries
    # feedback, while approve_variant_click carries structured approval.
    #
    # The same pause-handling covers agent-initiated direct interrupts
    # (flag_dataset_issue): those pause the graph WITHOUT creating a
    # review_session, so review_is_open() alone misses them and the old
    # code streamed from the checkpoint — re-executing the interrupted
    # tool node, re-logging, and re-interrupting in a loop. The
    # snapshot_has_pending_interrupt() check catches any pending
    # interrupt() and re-renders the gate instead, so send_message can
    # resume it properly with the human's typed feedback.
    try:
        snapshot = await _GRAPH.aget_state(config)
        saved_values = snapshot.values if snapshot else {}
        is_paused_at_hitl = (
            review_ctl.review_is_open(saved_values.get("review_session"))
            or review_ctl.snapshot_has_pending_interrupt(snapshot)
        )
        has_broken_hitl_state = bool(saved_values.get("active_hitl")) and not is_paused_at_hitl
    except Exception as e:
        logger.warning(f"resume_session: aget_state failed (non-fatal): {e}")
        saved_values = {}
        is_paused_at_hitl = False
        has_broken_hitl_state = False

    if has_broken_hitl_state:
        chat_messages.append({
            "role": "assistant",
            "content": (
                "**This saved checkpoint has inconsistent HITL state.** It has "
                "`active_hitl=True` but no open `review_session`, so the app "
                "cannot safely reconstruct the approval contract or consume a "
                "resume value as human approval. Start from a clean cloned "
                "checkpoint before the gate, or rerun this phase."
            ),
        })
        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state
        return

    if is_paused_at_hitl:
        # Re-render the gate UI from saved state instead of streaming.
        saved_pool = list(saved_values.get("variant_pool", []) or [])
        saved_proposal = _proposal_from_review_session(
            saved_values.get("review_session"), saved_pool
        )
        # Resume recovery: if the checkpoint's saved proposal is empty but
        # the pool has variants, surface the pool as approvable candidates
        # so the Proposal panel populates and the Approval controls enable.
        # Without this the gate renders with one variant in the workbench
        # but nothing to approve, and approval of a pool variant would be
        # rejected by hitl_check.
        if not saved_proposal and saved_pool:
            saved_proposal = [
                {"variant": v, "rationale": "", "presented_at": "",
                 "recommendation": None, "tradeoffs": [],
                 "metric_highlights": {}, "proposal_rationale": ""}
                for v in saved_pool
                if isinstance(v, dict) and v.get("id")
            ]
            logger.info(
                "resume_session: saved proposal empty — recovered "
                "approvable candidates from the variant pool"
            )
        proposal.clear()
        proposal.extend(saved_proposal)
        if saved_pool:
            variant_pool.clear()
            variant_pool.extend(saved_pool)
            # Materialize previews for the bottom workbench filmstrip and,
            # separately, the main review gallery if the agent had already
            # presented candidates.
            try:
                wd = state.get("working_dir") or (
                    saved_values.get("dataset", {}).get("working_dir", "")
                    if isinstance(saved_values.get("dataset"), dict) else ""
                )
                if not wd and saved_pool:
                    fp = saved_pool[0].get("file_path")
                    if fp:
                        wd = str(Path(fp).parent)
                if wd:
                    # State authority: image_space drives autostretch.
                    # Refuse on missing/invalid — see Metadata.image_space.
                    try:
                        image_space_resumed = _resolve_image_space(saved_values)
                    except RuntimeError as e:
                        logger.warning(
                            f"resume_session: cannot derive image_space, "
                            f"skipping preview generation: {e}"
                        )
                        raise
                    is_linear_resumed = (image_space_resumed == "linear")
                    pool_gallery_images.clear()
                    pool_gallery_images.extend(
                        _variant_gallery_items(saved_pool, wd, is_linear_resumed)
                    )
                    review_variants = _proposal_variants(saved_proposal)
                    gallery_images.clear()
                    gallery_images.extend(
                        _variant_gallery_items(review_variants, wd, is_linear_resumed)
                    )
                    state["working_dir"] = wd
            except Exception as e:
                logger.warning(
                    f"resume_session: variant preview generation failed (non-fatal): {e}"
                )

        chat_messages.append({
            "role": "assistant",
            "content": (
                "**Session paused at an HITL gate.** Review the presented "
                "candidate(s), or use the pool filmstrip for context/debugging. "
                "Approve a presented candidate or send feedback to iterate. "
                "Pasting the resume thread does not auto-advance — your "
                "response is what closes the gate."
            ),
        })
        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state
        return

    # Not paused at a gate — safe to stream a continuation. Empty resume
    # value is inert: it doesn't get treated as approval or feedback by
    # any hitl_check path because no interrupt is currently waiting.
    try:
        async for chat_msgs, act_log, gal_imgs, pool_gal_imgs, vpool, vprop in _stream_graph(
            _GRAPH, config, Command(resume=""),
            chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal,
            state.get("working_dir", ""), state.get("is_linear", True),
        ):
            yield chat_msgs, act_log, gal_imgs, pool_gal_imgs, vpool, vprop, state
    except Exception as e:
        logger.exception(f"Resume error: {e}")
        chat_messages.append({"role": "assistant", "content": f"Error: {e}"})
        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state


async def _check_resume_diffs(
    resume_id: str,
    chat_messages: list[dict],
    activity_log: list[dict],
    gallery_images: list[tuple],
    pool_gallery_images: list[tuple],
    variant_pool: list[dict],
    proposal: list[dict],
    state: dict,
):
    """
    Check for settings diffs before resuming. If diffs found, show warning
    and make Confirm Resume button visible. If no diffs, proceed with resume.

    Yields: (chat, activity, review_gallery, pool_gallery, variant_pool, proposal, state, confirm_btn_update)
    """
    resume_id = _first(resume_id)
    if gallery_images is None:
        gallery_images = []
    if pool_gallery_images is None:
        pool_gallery_images = []
    if variant_pool is None:
        variant_pool = []
    if proposal is None:
        proposal = []
    confirm_hidden = gr.update(visible=False)
    confirm_visible = gr.update(visible=True)

    if not resume_id.strip():
        chat_messages.append({"role": "assistant", "content": "Please enter a thread ID to resume."})
        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state, confirm_hidden
        return
        
    err = _llm_preflight()
    if err:
        chat_messages.append({"role": "assistant", "content": err})
        yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state, confirm_hidden
        return

    # Look up the original session's settings
    working_dir = _lookup_session_dir(resume_id)
    if working_dir:
        original = _load_settings_snapshot(working_dir)
    else:
        original = None

    if original:
        current = _build_settings_snapshot()
        diffs = _diff_settings(original, current)

        if diffs:
            diff_text = "\n".join(diffs)
            chat_messages.append({
                "role": "assistant",
                "content": (
                    f"**Settings changed** since session `{resume_id}` started:\n\n"
                    f"{diff_text}\n\n"
                    f"Click **Confirm Resume** to proceed with the new settings, "
                    f"or update the tabs and click **Resume** to re-check."
                ),
            })
            yield chat_messages, activity_log, gallery_images, pool_gallery_images, variant_pool, proposal, state, confirm_visible
            return

    # No diffs (or no snapshot found) — proceed directly
    async for result in resume_session(
        resume_id, chat_messages, activity_log, gallery_images,
        pool_gallery_images, variant_pool, proposal, state,
    ):
        yield *result, confirm_hidden


# ── Settings helpers ─────────────────────────────────────────────────────────


# ── Catalogo modelli: Ollama locale (priorità) + cloud ────────────────────────

_API_KEY_ENV = {
    "together": "TOGETHER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}
_OLLAMA_INSTALLED: set[str] = set()   # aggiornato a ogni rilevamento


def _cloud_models() -> list[tuple[str, str]]:
    """(nome, provider) dei modelli cloud, letti da _MODEL_DEFAULTS."""
    from muphrid.config import _MODEL_DEFAULTS
    return [(n, d["provider"]) for n, d in _MODEL_DEFAULTS.items() if d["provider"] != "ollama"]


def _has_key(provider: str) -> bool:
    env = _API_KEY_ENV.get(provider)
    return bool(env and os.environ.get(env, "").strip())


def _build_model_choices() -> tuple[list[tuple[str, str]], list[str], str]:
    """Ritorna (choices per il Dropdown, nomi Ollama installati, messaggio di stato)."""
    global _OLLAMA_INSTALLED
    from muphrid.config import list_ollama_models, OllamaUnavailable
    try:
        models = list_ollama_models()
        ollama_msg = (f"🖥️ Ollama attivo — {len(models)} modelli locali." if models else
                      "🖥️ Ollama attivo ma nessun modello installato (`ollama pull <modello>`).")
    except OllamaUnavailable as exc:
        models, ollama_msg = [], f"⚠️ {exc}"
    except Exception as exc:
        models, ollama_msg = [], f"⚠️ Errore nel rilevamento di Ollama: {exc}"
    _OLLAMA_INSTALLED = {m["name"] for m in models}

    # Prima i modelli locali...
    choices = [(f"🖥️ {m['name']} — {m['size_gb']} GB · locale", m["name"]) for m in models]
    # ...poi quelli cloud, con lo stato della chiave API
    cloud = _cloud_models()
    with_key = 0
    for name, prov in cloud:
        ok = _has_key(prov)
        with_key += ok
        choices.append((f"☁️ {name} · {prov} {'🔑' if ok else '🔒 chiave mancante'}", name))

    status = f"{ollama_msg}  \n☁️ Cloud: {with_key}/{len(cloud)} modelli con chiave API configurata."
    return choices, [m["name"] for m in models], status


def _pick_default_model(ollama_names: list[str], preferred: str = "") -> str | None:
    """Priorità: scelta esplicita valida → primo Ollama → primo cloud con chiave → primo cloud."""
    cloud = _cloud_models()
    if preferred and preferred in ollama_names + [n for n, _ in cloud]:
        return preferred
    if ollama_names:
        return ollama_names[0]
    for name, prov in cloud:
        if _has_key(prov):
            return name
    return cloud[0][0] if cloud else None


def _resolve_provider(model: str) -> str:
    """Il provider si ricava SEMPRE dal modello selezionato."""
    if model in _OLLAMA_INSTALLED:
        return "ollama"
    for name, prov in _cloud_models():
        if name == model:
            return prov
    return "ollama"   # nome digitato a mano → trattato come modello locale


def _strip_model_label(label: str) -> str:
    """Strip the size suffix from a dropdown entry ("name — 5.6 GB" -> "name").

    Accepts the bare model name too. Handles em-dash, en-dash, hyphen with
    surrounding spaces, and the "name (5.6 GB)" shape; unknown formats are
    returned untouched.
    """
    if not isinstance(label, str):
        return label
    text = label.strip()
    # "name (5.6 GB)" shape
    import re as _re
    m = _re.match(r"^(.*?)\s*\((?:[0-9.]+\s*(?:GB|MB|KB|TB))\)$", text, _re.IGNORECASE)
    if m and m.group(1).strip():
        return m.group(1).strip()
    for sep in (" — ", " – ", " | ", " - "):
        if sep in text:
            head, _, tail = text.partition(sep)
            # Only treat as size suffix if the tail looks like one.
            if _re.match(r"^[0-9.]+\s*(?:GB|MB|KB|TB)$", tail.strip(), _re.IGNORECASE):
                return head.strip()
    return text


def _apply_ui_settings(
    recursion_limit, max_tools_phase, max_consecutive, max_nudges,
    max_silent_hitl,
    phase_linear, phase_stretch, phase_nonlinear,
    cleanup_runs, prune_analysis,
    llm_model,
):
    """Apply all UI settings to os.environ. Called before start_session via .then() chaining."""
    llm_model = _strip_model_label(_first(llm_model)) or ""
    os.environ["LLM_MODEL"] = llm_model
    os.environ["LLM_PROVIDER"] = _resolve_provider(llm_model) if llm_model else ""
    os.environ["RECURSION_LIMIT"] = str(int(recursion_limit))
    os.environ["MAX_TOOLS_PER_PHASE"] = str(int(max_tools_phase))
    os.environ["MAX_CONSECUTIVE_SAME_TOOL"] = str(int(max_consecutive))
    os.environ["MAX_AUTONOMOUS_NUDGES"] = str(int(max_nudges))
    os.environ["MAX_SILENT_HITL_TOOLS"] = str(int(max_silent_hitl))
    # Per-phase overrides — only the phases exposed in the UI
    os.environ["MAX_TOOLS_LINEAR"] = str(int(phase_linear))
    os.environ["MAX_TOOLS_STRETCH"] = str(int(phase_stretch))
    os.environ["MAX_TOOLS_NONLINEAR"] = str(int(phase_nonlinear))
    # Preprocessing phases use global default (from processing.toml)
    os.environ["CLEANUP_PREVIOUS_RUNS"] = "true" if cleanup_runs else "false"
    os.environ["PRUNE_PHASE_ANALYSIS"] = "true" if prune_analysis else "false"


def _format_model_info(model_name: str) -> str:
    model_name = _strip_model_label(_first(model_name)) or ""
    if not model_name:
        return ""
    from muphrid.config import _get_model_defaults, ConfigError
    provider = _resolve_provider(model_name)
    try:
        defaults = _get_model_defaults(model_name, provider)
    except ConfigError:
        return f"**{model_name}**: provider non configurato in `_MODEL_DEFAULTS`."
    temp = defaults["temperature"]
    lines = [f"**{model_name}** — provider: {provider}, "
             f"temperature: {temp if temp is not None else 'fixed by model'}, "
             f"thinking: {'enabled' if defaults['thinking'] else 'disabled'}"]
    if defaults.get("thinking_budget", 0) > 0:
        lines.append(f"Thinking budget: {defaults['thinking_budget']} tokens")
    if provider == "ollama":
        lines.append("🖥️ Esecuzione locale, nessuna chiave API richiesta.")
    else:
        env = _API_KEY_ENV.get(provider, "")
        lines.append(f"✅ `{env}` configurata." if _has_key(provider)
                     else f"❌ `{env}` mancante: aggiungila al `.env` e riavvia.")
    return "  \n".join(lines)
    
    
def _refresh_model_choices(current):
    current = _strip_model_label(_first(current)) or ""
    choices, ollama_names, status = _build_model_choices()
    value = _pick_default_model(ollama_names, current)   # mantiene la scelta se è ancora valida
    return gr.update(choices=choices, value=value), status, _format_model_info(value) if value else ""
    
    
    
def _llm_preflight() -> str | None:
    model = os.environ.get("LLM_MODEL", "").strip()
    provider = os.environ.get("LLM_PROVIDER", "").strip()
    if not model:
        return "**Nessun modello selezionato.** Scegline uno in **Impostazioni → Modello**."
    if provider == "ollama":
        from muphrid.config import list_ollama_models, OllamaUnavailable
        try:
            installed = {m["name"] for m in list_ollama_models()}
        except OllamaUnavailable as exc:
            return (f"**Ollama non disponibile:** {exc}  \n"
                    "Avvialo, oppure scegli un modello ☁️ cloud (es. `claude-sonnet-4-6`) "
                    "in **Impostazioni → Modello**.")
        if model not in installed:
            return f"**Il modello `{model}` non è installato in Ollama.** Esegui `ollama pull {model}`."
        return None
    env = _API_KEY_ENV.get(provider)
    if env and not os.environ.get(env, "").strip():
        return f"**Chiave `{env}` mancante** per `{model}`: aggiungila al `.env` e riavvia."
    return None


# ── Session settings snapshot & diff ──────────────────────────────────────────


def _build_settings_snapshot() -> dict:
    """Capture current runtime settings into a dict for later diff comparison."""
    from muphrid.graph.hitl import (
        is_autonomous, vlm_autonomous,
        vlm_window_cap, TOOL_TO_HITL, is_enabled,
    )
    return {
        "model": os.environ.get("LLM_MODEL", ""),
        "autonomous": is_autonomous(),
        # vlm_hitl is always True (collaboration requires it). Kept in the
        # snapshot dict for display.
        "vlm_hitl": True,
        "vlm_autonomous": vlm_autonomous(),
        "vlm_retention_max_images": vlm_window_cap(),
        "recursion_limit": int(os.environ.get("RECURSION_LIMIT", "200")),
        "max_tools_per_phase": int(os.environ.get("MAX_TOOLS_PER_PHASE", "30")),
        "max_consecutive_same_tool": int(os.environ.get("MAX_CONSECUTIVE_SAME_TOOL", "3")),
        "max_autonomous_nudges": int(os.environ.get("MAX_AUTONOMOUS_NUDGES", "2")),
        "max_silent_hitl_tools": int(os.environ.get("MAX_SILENT_HITL_TOOLS", "3")),
        "max_tools_ingest": int(os.environ.get("MAX_TOOLS_INGEST", "5")),
        "max_tools_calibration": int(os.environ.get("MAX_TOOLS_CALIBRATION", "10")),
        "max_tools_registration": int(os.environ.get("MAX_TOOLS_REGISTRATION", "5")),
        "max_tools_analysis": int(os.environ.get("MAX_TOOLS_ANALYSIS", "5")),
        "max_tools_stacking": int(os.environ.get("MAX_TOOLS_STACKING", "10")),
        "max_tools_linear": int(os.environ.get("MAX_TOOLS_LINEAR", "20")),
        "max_tools_stretch": int(os.environ.get("MAX_TOOLS_STRETCH", "25")),
        "max_tools_nonlinear": int(os.environ.get("MAX_TOOLS_NONLINEAR", "25")),
        "max_tools_export": int(os.environ.get("MAX_TOOLS_EXPORT", "5")),
        "cleanup_previous_runs": os.environ.get("CLEANUP_PREVIOUS_RUNS", "true").lower() == "true",
        "prune_phase_analysis": os.environ.get("PRUNE_PHASE_ANALYSIS", "true").lower() == "true",
        "hitl": {
            hitl_key: is_enabled(hitl_key)
            for hitl_key in TOOL_TO_HITL.values()
        },
    }


def _diff_settings(old: dict, new: dict) -> list[str]:
    """Compare two settings snapshots. Returns human-readable diff strings."""
    diffs = []
    # Top-level keys
    for key in old:
        if key == "hitl":
            continue
        if old.get(key) != new.get(key):
            old_val = old.get(key)
            new_val = new.get(key)
            label = key.replace("_", " ").title()
            diffs.append(f"- **{label}**: `{old_val}` → `{new_val}`")
    # HITL per-tool
    old_hitl = old.get("hitl", {})
    new_hitl = new.get("hitl", {})
    for tool_key in sorted(set(list(old_hitl.keys()) + list(new_hitl.keys()))):
        old_v = old_hitl.get(tool_key, False)
        new_v = new_hitl.get(tool_key, False)
        if old_v != new_v:
            status_old = "enabled" if old_v else "disabled"
            status_new = "enabled" if new_v else "disabled"
            diffs.append(f"- **HITL {tool_key}**: {status_old} → {status_new}")
    return diffs


# Session-index helpers moved to muphrid.sessions so CLI and Gradio share them.
from muphrid.sessions import (
    register_session as _register_session,
    lookup_session_dir as _lookup_session_dir,
)


def _browse_dataset_folder(current: str = ""):
    """Open the native folder picker and return the path for dataset_path.

    Runs scripts/folder_dialog.py (tkinter askdirectory) in a SEPARATE
    process, so the tkinter mainloop never interferes with Gradio's asyncio
    event loop.

    Robustness rules (learned the hard way — this used to fail silently):
      - The helper is launched with sys.executable, never "python": the
        Gradio process may be running under a venv (uv run ...) whose
        interpreter is not the "python" first on PATH — or there may be no
        "python" on PATH at all (Windows Store alias).
      - The helper path is resolved relative to THIS file (../scripts/
        folder_dialog.py), never relative to the cwd: the app is often
        launched from a different directory.
      - The result comes back via a temp file whose path is passed as
        argv[2] (UTF-8 write), with stdout as fallback: on Windows the
        stdout pipe can mangle non-ASCII paths or be dropped.
      - ANY failure is logged with logger.error AND surfaced in the UI
        (gr.Warning + the textbox itself), so a broken dialog is never
        invisible again.
    """
    current = _first(current)
    helper = Path(__file__).resolve().parent.parent / "scripts" / "folder_dialog.py"
    if not helper.exists():
        msg = f"Cartella-dialog non trovato: {helper}"
        logger.error(msg)
        gr.Warning(msg)
        return gr.update(value=current), f"❌ {msg}"

    import subprocess
    import tempfile

    result_file = ""
    try:
        with tempfile.NamedTemporaryFile(
            prefix="muphrid_pick_", suffix=".txt", delete=False
        ) as tf:
            result_file = tf.name
        cmd = [sys.executable, str(helper), current or "", result_file]
        logger.info(f"folder picker: launching {cmd}")
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"folder_dialog exited with code {proc.returncode}: "
                f"{(proc.stderr or proc.stdout or '').strip()[:500]}"
            )
    except Exception as e:
        msg = f"Impossibile aprire la finestra di scelta cartella: {e}"
        logger.error(f"{msg}\n{traceback.format_exc()}")
        gr.Warning(msg)
        try:
            if result_file:
                os.unlink(result_file)
        except OSError:
            pass
        return gr.update(value=current), f"❌ {msg}"

    # Result channel #1: temp file (reliable on Windows, survives encoding)
    chosen = ""
    try:
        if result_file and os.path.exists(result_file):
            chosen = Path(result_file).read_text(encoding="utf-8").strip()
    except OSError as e:
        logger.warning(f"could not read result file {result_file}: {e}")
    finally:
        try:
            if result_file:
                os.unlink(result_file)
        except OSError:
            pass
    # Result channel #2: stdout fallback (non-empty only when a folder was chosen)
    if not chosen and proc.stdout:
        chosen = proc.stdout.strip()
    if not chosen:
        # Cancelled or nothing selected: leave the textbox unchanged, no noise
        return gr.update(), ""
    return gr.update(value=chosen), f"✅ Cartella selezionata"


def _target_choices() -> list[tuple[str, str]]:
    """Popolari prima, poi il resto. Etichetta con alias, valore = designazione."""
    ordered = list(POPULAR_TARGETS) + [n for n in TARGET_CATALOG if n not in POPULAR_TARGETS]
    out: list[tuple[str, str]] = []
    for name in ordered:
        aliases = TARGET_CATALOG[name].get("aliases", [])
        label = f"{name} — {', '.join(aliases)}" if aliases else name
        out.append((label, name))
    return out


def _target_coords_md(target) -> str:
    """Riga RA/Dec sotto il campo Target; vuota se il nome non è in catalogo."""
    try:
        line = coords_preview(_first(target))
        return f"*{line}*" if line else ""
    except Exception:
        return ""


def _prefill_target_from_dataset(dataset_path, current_target, last_auto):
    """
    Precompila il Target dagli header FITS del dataset.
    - Una scelta manuale non viene mai sovrascritta.
    - Se il dataset non dà match (target fuori catalogo, RAW, nessun FITS),
      il campo resta vuoto; un'eventuale proposta del dataset precedente
      viene rimossa per non lasciare un target sbagliato.
    """
    current = _first(current_target).strip()
    last_auto = _first(last_auto).strip()

    # Valore inserito dall'utente: non lo tocco
    if current and current != last_auto:
        return gr.update(), _target_coords_md(current), last_auto

    path = _first(dataset_path).strip()
    guess = None
    if path:
        try:
            guess = suggest_target_from_dataset(path)
        except Exception as e:
            logger.warning(f"Target auto-suggest failed: {e}")

    if guess:
        return gr.update(value=guess), _target_coords_md(guess), guess
    return gr.update(value=None), "", ""



def _update_fits_equipment_md(dataset_path) -> str:
    """
    Descriptive FITS-equipment panel updater. Reads the first FITS file under
    the chosen dataset with astropy and returns the formatted summary.
    Any error is logged; the panel shows 'dati non disponibili' — never raises,
    so a bad path cannot break the UI.
    """
    try:
        from muphrid.fits_equipment import extract_fits_equipment, format_equipment_md
        info = extract_fits_equipment(_first(dataset_path))
        return format_equipment_md(info)
    except Exception as e:
        logger.error("FITS equipment panel update failed: %s", e)
        return "**Attrezzatura rilevata (header FITS)**\n\n*dati non disponibili*"


def _save_settings_snapshot(working_dir: str):
    """Write current settings to settings.json in the run directory."""
    snapshot = _build_settings_snapshot()
    settings_path = Path(working_dir) / "settings.json"
    settings_path.write_text(json.dumps(snapshot, indent=2))
    logger.info(f"Settings snapshot saved to {settings_path}")


def _load_settings_snapshot(working_dir: str) -> dict | None:
    """Read settings.json from a run directory."""
    settings_path = Path(working_dir) / "settings.json"
    if not settings_path.exists():
        return None
    try:
        return json.loads(settings_path.read_text())
    except (json.JSONDecodeError, OSError):
        return None


# ── Layout ───────────────────────────────────────────────────────────────────


def build_app() -> gr.Blocks:
    hitl_defaults = _load_hitl_defaults()
    equip_defaults = _load_equipment_defaults()
    env_defaults = _load_processing_defaults()
    hitl_tools = hitl_defaults.get("hitl", {})

    # CSS: pulsing animation for the "Agent is working" banner. The pulse is
    # the visual signal that the agent is alive and iterating, not the UI
    # being frozen. Background-color modulation reads better than opacity at
    # a glance because the surrounding chrome stays at full contrast.
    blocks_css = """
    @keyframes muphrid-working-pulse {
        0%, 100% { background-color: rgba(96, 156, 247, 0.08); }
        50% { background-color: rgba(96, 156, 247, 0.28); }
    }
    .muphrid-working-banner {
        animation: muphrid-working-pulse 1.6s ease-in-out infinite;
        padding: 0.6rem 0.9rem;
        border-radius: 6px;
        border: 1px solid rgba(96, 156, 247, 0.35);
        margin-bottom: 0.4rem;
    }
    /* ── Layout aggiuntivo (solo struttura, nessun cambio di tema) ── */
    .mu-header h1 { margin: 0.2rem 0 0 !important; font-size: 1.6rem !important; letter-spacing: .02em; }
    .mu-header p  { margin: 0 0 0.4rem !important; opacity: .65; }
    .mu-panel {
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 0.6rem 0.75rem !important;
        background: rgba(255, 255, 255, 0.02);
    }
    .mu-title h3 {
        margin: 0.1rem 0 0.5rem !important;
        font-size: 0.85rem !important;
        text-transform: uppercase;
        letter-spacing: .1em;
        opacity: .7;
    }
    .mu-approve-btn { min-height: 46px; font-weight: 600; }
    /* ── Allineamento bottone Sfoglia ↔ textbox Dataset path ── */
    /* ── Badge etichetta Dataset path ── */
    .mu-field-label,
    .mu-field-label > div {
        padding: 0 !important;
        margin: 0 !important;
        min-height: 0 !important;
    }
    .mu-dataset-block {
        gap: 0.5rem !important;
        padding: 0 var(--block-padding, 12px) !important;
    }
    .mu-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        background: #2563eb;      /* stesso blu del badge attuale */
        color: #ffffff;
        font-weight: 600;
        font-size: 0.85rem;
    }

    /* ── Riga campo + pulsante ── */
    .mu-browse-row {
        display: flex !important;
        flex-wrap: nowrap !important;
        align-items: stretch !important;   /* stessa altezza per entrambi */
        gap: 0.4rem !important;
    }
    .mu-browse-row > .mu-dataset-input {
        flex: 1 1 auto !important;
        min-width: 0 !important;
        padding: 0 !important;
        margin: 0 !important;
    }
    .mu-browse-btn {
        flex: 0 0 48px !important;
        width: 48px !important;
        min-width: 48px !important;
        height: auto !important;           /* si adatta all'altezza dell'input */
        min-height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
        font-size: 1.2rem !important;
    }

    /* ── Messaggio di stato: niente barra di scorrimento ── */
    .mu-browse-status {
        min-height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    .mu-browse-status,
    .mu-browse-status * {
        overflow: visible !important;
        white-space: normal !important;
        word-break: break-all !important;
    }
    .mu-browse-status p {
        margin: 0 !important;
        font-size: 0.8rem;
        opacity: 0.8;
    }
    .mu-dataset-input input { text-overflow: ellipsis; padding-right: 28px !important; }
    """

    # NOTE on css placement: in Gradio 6.0+, `css` was moved from
    # gr.Blocks() to launch(). build_app() returns the Blocks object;
    # the caller (main()) is responsible for passing css= to launch().
    # We attach the CSS as an attribute on the returned Blocks so
    # main() can pick it up without having to import blocks_css.
    with gr.Blocks(title="AstroAI") as app:
        app._muphrid_css = blocks_css # consumed by main() at launch time
        session_state = gr.State({
            "thread_id": None,
            "config": None,
            "working_dir": "",
            "is_linear": True,
        })
        # Per-session variant pool — passive history of every variant the
        # agent has produced this segment. Drives the read-only "Pool"
        # panel; the agent does not have to call any tool to populate it
        # (variant_snapshot in the graph builds it automatically).
        variant_pool_state = gr.State([])
        # Per-session proposal — the agent's curated subset, populated only
        # when the agent calls the `present_for_review` tool. Drives the
        # Approve buttons. Each entry: {"variant": Variant, "rationale":
        # str, "presented_at": str}. Empty until the agent surfaces
        # candidates; the panel shows an explicit empty-state message in
        # that case rather than auto-populating from the pool.
        proposal_state = gr.State([])
        # Boolean flag tracking whether a graph stream is currently in flight.
        # Drives the working-banner visibility and msg_input.interactive lock.
        # Each async-generator handler sets True on entry, False on exit
        # (including the except path). See render_streaming_state below for
        # the reactive bindings.
        is_streaming_state = gr.State(False)

                # ── Header ───────────────────────────────────────────────────
        gr.Markdown(
            "# 🔭 AstroAI\nAgente LLM per il post-processing astrofotografico",
            elem_classes=["mu-header"],
        )

        with gr.Tabs():
            # ══════════════════════════════════════════════════════════
            # 1. WORKSPACE — tutto il lavoro operativo in un'unica vista
            # ══════════════════════════════════════════════════════════
            with gr.Tab("🛰️ Workspace"):
                with gr.Row(equal_height=False):

                    # ── Colonna sinistra: SESSIONE ──────────────────────
                    with gr.Column(scale=3, min_width=280, elem_classes=["mu-panel"]):
                        gr.Markdown("### Sessione", elem_classes=["mu-title"])

                        with gr.Accordion("▶ Nuova sessione", open=True):
                            with gr.Column(min_width=0, elem_classes=["mu-dataset-block"]):
                                gr.HTML(
                                    '<span class="mu-badge">Dataset path</span>',
                                    elem_classes=["mu-field-label"],
                                )
                                with gr.Row(equal_height=True, elem_classes=["mu-browse-row"]):
                                    dataset_path = gr.Textbox(
                                        show_label=False,
                                        container=False,
                                        placeholder="/path/to/dataset",
                                        scale=1,
                                        min_width=0,
                                        lines=1,
                                        max_lines=1,
                                        elem_classes=["mu-dataset-input"],
                                    )
                                    browse_btn = gr.Button(
                                        "📂",
                                        scale=0,
                                        min_width=48,
                                        elem_classes=["mu-browse-btn"],
                                    )
                                browse_status = gr.Markdown("", elem_classes=["mu-browse-status"])
                            target_name = gr.Dropdown(
                                label="Target (es. M42, NGC 7000)",
                                choices=_target_choices(),
                                value=None,
                                allow_custom_value=True,   # nomi fuori catalogo accettati e risolti online come prima
                                filterable=True,
                            )
                            target_coords = gr.Markdown("")
                            target_autofill_state = gr.State("")
                            with gr.Row():
                                bortle_input = gr.Number(
                                    label="Bortle (1-9)",
                                    value=None,
                                    minimum=None,
                                    maximum=9,
                                    precision=0,
                                    min_width=90,
                                )
                                sqm_input = gr.Number(
                                    label="SQM",
                                    value=None,
                                    min_width=90,
                                )
                            remove_stars_input = gr.Dropdown(
                                label="Rimozione stelle",
                                choices=[("Auto (ask via HITL)", "none"), ("Yes", "yes"), ("No", "no")],
                                value="none",
                            )
                            start_btn = gr.Button("🚀 Avvia elaborazione", variant="primary")
                            stop_btn = gr.Button("⏹ Stop elaborazione", variant="stop", visible=False)

                        with gr.Accordion("⟲ Riprendi sessione", open=False):
                            _sessions_initial = _list_previous_sessions()

                            with gr.Column(min_width=0, elem_classes=["mu-dataset-block"]):
                                gr.HTML('<span class="mu-badge">Sessioni precedenti</span>',
                                        elem_classes=["mu-field-label"])
                                with gr.Row(equal_height=True, elem_classes=["mu-browse-row"]):
                                    sessions_dd = gr.Dropdown(
                                        show_label=False, container=False,
                                        choices=_sessions_initial, value=None,
                                        interactive=True, filterable=True,
                                        scale=1, min_width=0,
                                        elem_classes=["mu-dataset-input"],
                                    )
                                    sessions_refresh_btn = gr.Button(
                                        "↻", scale=0, min_width=48,
                                        elem_classes=["mu-browse-btn"],
                                    )
                                sessions_status_md = gr.Markdown(
                                    _session_status_text(_sessions_initial),
                                    elem_classes=["mu-browse-status"],
                                )

                            resume_id = gr.Textbox(
                                label="Thread ID (es. run-m42-...)",
                                lines=1, max_lines=1,
                            )

                            with gr.Row(equal_height=True):
                                resume_btn = gr.Button("Resume", variant="secondary",
                                                       scale=1, min_width=0)
                                confirm_resume_btn = gr.Button("⚠️ Conferma ripresa", variant="stop",
                                                               visible=False, scale=1, min_width=0)

                        with gr.Accordion("🔧 Attrezzatura", open=False):
                            gr.Markdown(
                                "*Lascia vuoto per rilevare automaticamente da FITS/EXIF.*"
                            )
                            # Descrittivo di sola lettura: parametri letti dagli
                            # header FITS del dataset scelto (compila al cambio
                            # della cartella, stesso evento che aggiorna path e
                            # target). Solo informativo — gli override manuali
                            # qui sotto vincono comunque a ingest time.
                            equipment_md = gr.Markdown(
                                "**Attrezzatura rilevata (header FITS)**\n\n"
                                "*scegli un dataset...*",
                                label="Attrezzatura rilevata",
                            )
                            pixel_size = gr.Number(
                                label="Pixel size (µm)",
                                value=equip_defaults.get("camera", {}).get("pixel_size_um"),
                                info="Not in EXIF for any DSLR/mirrorless",
                            )
                            sensor_type = gr.Dropdown(
                                label="Sensor type",
                                choices=["", "bayer", "xtrans", "mono"],
                                value=equip_defaults.get("camera", {}).get("sensor_type", ""),
                                info="Required for X-Trans (Fuji) to enable 3-pass demosaic.",
                            )
                            focal_length = gr.Number(
                                label="Focal length (mm)",
                                value=equip_defaults.get("optics", {}).get("focal_length_mm"),
                                info="Approximate value for plate solving. Measured value from plate solve takes precedence.",
                            )

                        with gr.Accordion("📝 Note di sessione", open=False):
                            notes_input = gr.Textbox(
                                label="Notes",
                                info="Contesto libero inserito nel prompt iniziale dell'agente.",
                                placeholder="Shot with Optolong L-eNhance duoband filter\nVery poor seeing — FWHM likely > 4px",
                                lines=6,
                                max_lines=20,
                            )

                    # ── Colonna centrale: REVISIONE + APPROVAZIONE ─────
                    with gr.Column(scale=5, min_width=380, elem_classes=["mu-panel"]):
                        gr.Markdown("### Revisione", elem_classes=["mu-title"])
                        gallery = gr.Gallery(
                            label="HITL Review / Presented Candidates",
                            columns=2,
                            height=460,
                            allow_preview=True,
                            buttons=["download"],
                            object_fit="contain",
                            interactive=False,
                        )

                        # Pannello Proposal — corpo identico all'originale
                        with gr.Group():
                            @gr.render(inputs=[proposal_state, is_streaming_state])
                            def render_proposal_panel(proposal, streaming):
                                if streaming:
                                    gr.Markdown(
                                        "### Proposal\n*Agent is iterating — proposals will "
                                        "be available for approval when it pauses.*"
                                    )
                                    return
                                if not proposal:
                                    gr.Markdown(
                                        "### Proposal\n*Agent hasn't surfaced anything for "
                                        "review at this gate yet. The workbench filmstrip "
                                        "shows what it's been working on; chat with the "
                                        "agent to ask it to present candidates.*"
                                    )
                                    return
                                gr.Markdown(
                                    f"### Proposal ({len(proposal)} for review)\n"
                                    f"*Click a presented image above to select it, or choose "
                                    f"by id below. Send questions or revision requests in chat.*"
                                )
                                artifact_entry = proposal[0] if proposal else {}
                                proposal_rationale = (
                                    artifact_entry.get("proposal_rationale", "") or ""
                                ).strip()
                                recommendation = artifact_entry.get("recommendation")
                                tradeoffs = artifact_entry.get("tradeoffs", []) or []
                                metric_highlights = artifact_entry.get("metric_highlights", {}) or {}
                                summary_lines = []
                                if recommendation:
                                    summary_lines.append(f"**Recommended:** `{recommendation}`")
                                    summary_lines.append(
                                        "*Recommendation is advisory; any presented candidate "
                                        "can be approved.*"
                                    )
                                if proposal_rationale:
                                    summary_lines.append(f"> {proposal_rationale}")
                                if tradeoffs:
                                    summary_lines.append("**Tradeoffs**")
                                    summary_lines.extend(f"- {t}" for t in tradeoffs)
                                if metric_highlights:
                                    bits = [f"{k}={v}" for k, v in metric_highlights.items()]
                                    if bits:
                                        summary_lines.append(
                                            f"**Proposal metrics:** {' · '.join(bits)}"
                                        )
                                if summary_lines:
                                    gr.Markdown("\n".join(summary_lines))
                                for entry in proposal:
                                    v = entry.get("variant", {}) or {}
                                    rationale = entry.get("rationale", "") or ""
                                    recommendation = entry.get("recommendation")
                                    vid = v.get("id", "?")
                                    label = v.get("label", "")
                                    metrics = v.get("metrics", {}) or {}
                                    metric_bits = []
                                    for key in ("gradient_magnitude", "snr_estimate", "signal_coverage_pct"):
                                        val = metrics.get(key)
                                        if val is None:
                                            continue
                                        short = key.split("_")[0]
                                        metric_bits.append(
                                            f"{short}={val:.3f}" if isinstance(val, float) else f"{short}={val}"
                                        )
                                    metric_str = " · ".join(metric_bits)
                                    with gr.Row():
                                        desc = f"**{vid}** — {label}"
                                        if metric_str:
                                            desc += f" \n*{metric_str}*"
                                        if rationale:
                                            desc += f" \n> {rationale}"
                                        if recommendation == vid:
                                            desc += " \n`Recommended`"
                                        gr.Markdown(desc)

                        # Controlli di approvazione — subito sotto le immagini
                        with gr.Group():
                            gr.Markdown("### Approvazione", elem_classes=["mu-title"])
                            approval_candidate = gr.Dropdown(
                                label="Candidato selezionato (clicca un'immagine o scegli per id)",
                                choices=[],
                                value=None,
                                interactive=False,
                            )
                            approval_note = gr.Textbox(
                                label="Nota di approvazione (opzionale)",
                                placeholder=(
                                    "Why this candidate is approved, e.g. best gradient "
                                    "balance without clipping. This is recorded with the "
                                    "approval action, not sent as chat feedback."
                                ),
                                lines=2,
                                max_lines=8,
                                interactive=False,
                            )
                            approve_candidate_btn = gr.Button(
                                "✅ Approva candidato selezionato",
                                variant="primary",
                                interactive=False,
                                elem_classes=["mu-approve-btn"],
                            )

                    # ── Colonna destra: CONVERSAZIONE + LOG ─────────────
                    with gr.Column(scale=5, min_width=380, elem_classes=["mu-panel"]):
                        gr.Markdown("### Conversazione", elem_classes=["mu-title"])
                        chatbot = gr.Chatbot(
                            label="AstroAI",
                            value=[],
                            height=620,
                            buttons=["copy", "copy_all"],
                        )
                        working_banner = gr.Markdown(
                            "🔄 **Agent is working** — i controlli sono bloccati mentre itera. "
                            "Riepilogo azioni in conversazione, dettagli tecnici nell'Activity Log",
                            visible=False,
                            elem_classes=["muphrid-working-banner"],
                        )
                        with gr.Row():
                            msg_input = gr.Textbox(
                                placeholder=(
                                    "Ask a question or request another iteration. "
                                    "Approval happens in the Proposal panel."
                                    " Shift+Enter or click Send."
                                ),
                                lines=2,
                                max_lines=20,
                                show_label=False,
                                container=False,
                                autoscroll=True,
                                submit_btn=True,
                                scale=10,
                            )
                        with gr.Accordion("📜 Activity Log", open=False):
                            activity = gr.Chatbot(
                                show_label=False,
                                height=360,
                                buttons=[],
                            )

                # ── Riga inferiore: POOL a tutta larghezza ──────────────
                with gr.Accordion("🧪 Agent Workbench / Pool", open=False):
                    pool_gallery = gr.Gallery(
                        label="Pool Filmstrip",
                        columns=8,
                        height=170,
                        allow_preview=True,
                        buttons=["download"],
                        object_fit="contain",
                        interactive=False,
                    )
                    gr.Markdown(
                        "*Live workbench history for transparency/debugging. "
                        "Images here are not approvable until the agent presents them for review.*"
                    )

                    @gr.render(inputs=variant_pool_state)
                    def render_pool_panel(variants):
                        if not variants:
                            gr.Markdown(
                                "*No variants yet this segment. "
                                "The pool fills automatically as the agent iterates.*"
                            )
                            return
                        gr.Markdown(f"*{len(variants)} variant{'s' if len(variants) != 1 else ''} in the current workbench.*")
                        for v in variants:
                            vid = v.get("id", "?")
                            label = v.get("label", "")
                            metrics = v.get("metrics", {}) or {}
                            metric_bits = []
                            for key in ("gradient_magnitude", "snr_estimate", "signal_coverage_pct"):
                                val = metrics.get(key)
                                if val is None:
                                    continue
                                short = key.split("_")[0]
                                metric_bits.append(
                                    f"{short}={val:.3f}" if isinstance(val, float) else f"{short}={val}"
                                )
                            metric_str = " · ".join(metric_bits)
                            desc = f"**{vid}** — {label}"
                            if metric_str:
                                desc += f" \n*{metric_str}*"
                            gr.Markdown(desc)

            # ══════════════════════════════════════════════════════════
            # 2. IMPOSTAZIONI — HITL, modello e limiti riuniti
            # ══════════════════════════════════════════════════════════
            with gr.Tab("⚙️ Impostazioni"):
                with gr.Tabs():

                    # ── 2a. Revisione umana (HITL) ──────────────────────
                    with gr.Tab("Revisione umana (HITL)"):
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=1, min_width=300, elem_classes=["mu-panel"]):
                                gr.Markdown("### Modalità", elem_classes=["mu-title"])
                                autonomous_mode = gr.Checkbox(
                                    label="Autonomous mode (skip all HITL)",
                                    value=hitl_defaults.get("autonomous", False),
                                )

                                gr.Markdown("### Silent-Tool Backstop", elem_classes=["mu-title"])
                                max_silent_hitl = gr.Number(
                                    label="Max silent HITL tools before forced interrupt",
                                    value=env_defaults["max_silent_hitl_tools"],
                                    precision=0,
                                    info="3 fits a typical 3-variant comparison; lower = more interrupts.",
                                )
                                with gr.Accordion("ℹ️ Come funziona", open=False):
                                    gr.Markdown(
                                        "During an active HITL conversation, the agent normally re-runs "
                                        "tools and narrates the comparison before the next interrupt fires "
                                        "— that's how multi-variant comparisons work. But an agent that "
                                        "never pauses to narrate can string together many tool calls while "
                                        "the human is locked out. This backstop forces an interrupt after N "
                                        "HITL-mapped tools have run since the agent last spoke. "
                                        "Set to 0 to disable."
                                    )

                                gr.Markdown("### VLM (Visual Language Model)", elem_classes=["mu-title"])
                                vlm_present = gr.Checkbox(
                                    label="VLM autonomous (agent sees the working image outside of HITL too)",
                                    value=hitl_defaults.get("vlm_autonomous", True),
                                )
                                vlm_retention = gr.Number(
                                    label="VLM retention cap (images)",
                                    value=hitl_defaults.get("vlm_retention_max_images", 8),
                                    precision=0,
                                    minimum=1,
                                    maximum=64,
                                    info=(
                                        "Sliding-window cap on the number of images retained in the agent's "
                                        "view. Active HITL gate variants are always shown in addition to "
                                        "this cap."
                                    ),
                                )
                                with gr.Accordion("ℹ️ Come funziona", open=False):
                                    gr.Markdown(
                                        "Preview images are injected as base64 into the agent's context so "
                                        "it can visually reason about results. VLM is always on during HITL "
                                        "conversations — collaboration on images requires the model to see "
                                        "what you're referencing. The autonomous toggle controls whether "
                                        "the agent has visual access outside HITL gates as well."
                                    )

                            with gr.Column(scale=2, min_width=420, elem_classes=["mu-panel"]):
                                gr.Markdown("### Checkpoint per tool", elem_classes=["mu-title"])
                                gr.Markdown("*Scegli dove vuoi intervenire. Ogni tool è indipendente.*")

                                _hitl_checkboxes = {}

                                def _hitl_cb(key, label, default=False):
                                    cb = gr.Checkbox(label=label, value=hitl_tools.get(key, {}).get("enabled", default))
                                    _hitl_checkboxes[key] = cb
                                    return cb

                                with gr.Row(equal_height=False):
                                    with gr.Column(min_width=200):
                                        gr.Markdown("**Calibration**")
                                        _hitl_cb("build_masters", "build_masters Master Frame Diagnostics")
                                        _hitl_cb("convert_sequence", "convert_sequence Sequence Conversion")
                                        _hitl_cb("calibrate", "calibrate Calibration")
                                        gr.Markdown("**Registration**")
                                        _hitl_cb("siril_register", "siril_register Registration")
                                        gr.Markdown("**Analysis**")
                                        _hitl_cb("analyze_frames", "analyze_frames Frame Analysis")
                                        gr.Markdown("**Stacking**")
                                        _hitl_cb("select_frames", "select_frames Frame Selection")
                                        _hitl_cb("siril_stack", "siril_stack Stack Results")
                                        _hitl_cb("auto_crop", "auto_crop Auto Crop")
                                    with gr.Column(min_width=200):
                                        gr.Markdown("**Linear**")
                                        _hitl_cb("remove_gradient", "remove_gradient Gradient Removal", default=True)
                                        _hitl_cb("color_calibrate", "color_calibrate Color Calibration")
                                        _hitl_cb("remove_green_noise", "remove_green_noise Green Noise Removal")
                                        _hitl_cb("noise_reduction", "noise_reduction Noise Reduction")
                                        _hitl_cb("deconvolution", "deconvolution Deconvolution")
                                        gr.Markdown("**Stretch**")
                                        _hitl_cb("stretch_image", "stretch_image Stretch", default=True)
                                        gr.Markdown("**Export**")
                                        _hitl_cb("export_final", "export_final Final Export Review", default=True)
                                    with gr.Column(min_width=200):
                                        gr.Markdown("**Non-linear**")
                                        _hitl_cb("star_removal", "star_removal Star Removal")
                                        _hitl_cb("curves_adjust", "curves_adjust Curves", default=True)
                                        _hitl_cb("local_contrast_enhance", "local_contrast_enhance Local Contrast")
                                        _hitl_cb("saturation_adjust", "saturation_adjust Saturation")
                                        _hitl_cb("star_restoration", "star_restoration Star Restoration", default=True)
                                        _hitl_cb("create_mask", "create_mask Mask Creation")
                                        _hitl_cb("reduce_stars", "reduce_stars Star Reduction")
                                        _hitl_cb("multiscale_process", "multiscale_process Multiscale Sharpening")
                                        _hitl_cb("selective_star_reblend", "selective_star_reblend Selective Star Reblend")
                                        _hitl_cb("enhance_star_color", "enhance_star_color Enhance Star Color")

                    # ── 2b. Modello ─────────────────────────────────────
                    with gr.Tab("Modello"):
                        with gr.Column(elem_classes=["mu-panel"]):
                            model_choices, ollama_names, models_status = _build_model_choices()
                            env_model = os.environ.get("LLM_MODEL", "").strip()
                            # All'avvio il modello del .env vince solo se è un Ollama installato,
                            # altrimenti si parte dal primo modello locale
                            initial_value = _pick_default_model(
                                ollama_names, env_model if env_model in ollama_names else ""
                            )

                            with gr.Row(equal_height=True):
                                llm_model = gr.Dropdown(
                                    label="LLM Model",
                                    choices=model_choices,
                                    value=initial_value,
                                    allow_custom_value=True,
                                    info=("🖥️ = Ollama locale (selezionato per primo se disponibile) · "
                                          "☁️ = cloud (🔑 chiave presente, 🔒 chiave mancante). "
                                          "Dopo aver avviato Ollama premi 'Aggiorna modelli'."),
                                    scale=4,
                                )
                                refresh_models = gr.Button("🔄 Aggiorna modelli", scale=1)
                            model_status = gr.Markdown(models_status)
                            model_info = gr.Markdown(_format_model_info(initial_value) if initial_value else "")

                    # ── 2c. Limiti e comportamento ──────────────────────
                    with gr.Tab("Limiti e comportamento"):
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=2, elem_classes=["mu-panel"]):
                                gr.Markdown("### Safety Limits", elem_classes=["mu-title"])
                                with gr.Row():
                                    recursion_limit = gr.Number(
                                        label="Recursion limit",
                                        value=env_defaults["recursion_limit"],
                                        precision=0,
                                        info=(
                                            "Max LangGraph node transitions per stream() call. "
                                            "~4 ticks per tool call plus ~6–10 extra per HITL gate "
                                            "and ~4 per feedback round. 200 covers a typical run "
                                            "with 4–6 gates and some iteration; bump to 300 for "
                                            "heavy iteration."
                                        ),
                                    )
                                    max_tools_phase = gr.Number(
                                        label="Max tools per phase (default)",
                                        value=env_defaults["max_tools_per_phase"],
                                        precision=0,
                                        info="Global default. Per-phase overrides below. 0 = unlimited.",
                                    )
                                with gr.Row():
                                    max_consecutive = gr.Number(
                                        label="Max identical tool calls per segment",
                                        value=env_defaults["max_consecutive_same_tool"],
                                        precision=0,
                                        info=(
                                            "Hard fail if agent calls a tool with identical args N times "
                                            "within the current segment (since last human input or phase advance). "
                                            "Counts interleaved repeats, not just strictly consecutive. 0 = disabled."
                                        ),
                                    )
                                    max_nudges = gr.Number(
                                        label="Max autonomous nudges",
                                        value=env_defaults["max_autonomous_nudges"],
                                        precision=0,
                                        info="Max consecutive text-only responses before failing.",
                                    )

                                gr.Markdown("### Per-Phase Overrides", elem_classes=["mu-title"])
                                gr.Markdown(
                                    "*Override the global default for phases that need more headroom. "
                                    "Preprocessing phases use the global default. "
                                    "Fine-grained control in `processing.toml`.*"
                                )
                                with gr.Row():
                                    phase_linear = gr.Number(label="Linear", value=env_defaults["max_tools_linear"], precision=0)
                                    phase_stretch = gr.Number(label="Stretch", value=env_defaults["max_tools_stretch"], precision=0)
                                    phase_nonlinear = gr.Number(label="Non-linear", value=env_defaults["max_tools_nonlinear"], precision=0)

                            with gr.Column(scale=1, elem_classes=["mu-panel"]):
                                gr.Markdown("### Behavior", elem_classes=["mu-title"])
                                cleanup_runs = gr.Checkbox(
                                    label="Clean up previous runs on fresh ingest",
                                    value=env_defaults["cleanup_previous_runs"],
                                    info="Delete previous run folders (runs/*) when starting a new session.",
                                )
                                prune_analysis = gr.Checkbox(
                                    label="Prune phase analysis from context",
                                    value=env_defaults["prune_phase_analysis"],
                                    info="Remove analyze_image outputs from completed phases to save context window.",
                                )

            # ══════════════════════════════════════════════════════════
            # 3. SISTEMA — invariato nei contenuti
            # ══════════════════════════════════════════════════════════
            with gr.Tab("🖥️ Sistema"):
                with gr.Column(elem_classes=["mu-panel"]):
                    with gr.Row(equal_height=True):
                        gr.Markdown(
                            "### Stato del sistema\n"
                            "Hardware rilevato al runtime, strumenti esterni e impostazioni "
                            "effettive per ogni strumento AI.",
                        )
                        refresh_system = gr.Button("🔄 Aggiorna stato sistema", scale=0)
                    system_md = gr.Markdown(_system_report_md(), label="Stato sistema")
                    refresh_system.click(fn=lambda: _system_report_md(), outputs=[system_md])


        # ── Event wiring ─────────────────────────────────────────────

        # Parametri comuni per la proposta automatica del Target
        # (usati sia dopo 📂 sia per il percorso digitato a mano).
        _prefill_target_kwargs = dict(
            fn=_prefill_target_from_dataset,
            inputs=[dataset_path, target_name, target_autofill_state],
            outputs=[target_name, target_coords, target_autofill_state],
        )
        
        
        
        
        # 📂 Sfoglia: native folder picker → dataset_path + visible status.
        # The handler returns (gr.update for the textbox, status markdown);
        # on any failure the error is logged AND shown in browse_status.
        browse_btn.click(
            fn=_browse_dataset_folder,
            inputs=[dataset_path],
            outputs=[dataset_path, browse_status],
        ).then(**_prefill_target_kwargs)

        # 🔧 Attrezzatura: descriptive FITS-header readout. Dedicated
        # .change() listener on the SAME dataset_path component — it does NOT
        # touch the browse handler above (separate event, no chain modified),
        # so folder pick and manual typing both refresh the readout. _first()
        # normalizes Gradio 6 list-wrapped payloads, as done for the target.
        dataset_path.change(
            fn=_update_fits_equipment_md,
            inputs=[dataset_path],
            outputs=[equipment_md],
        )
        
        # Target dal percorso digitato a mano: solo all'uscita dal
        # campo (blur) o con Invio (submit), non a ogni tasto.
        dataset_path.blur(**_prefill_target_kwargs)
        dataset_path.submit(**_prefill_target_kwargs)

        # Anteprima RA/Dec sotto il Target (lookup in memoria)
        target_name.change(
            fn=_target_coords_md,
            inputs=[target_name],
            outputs=[target_coords],
        )

        # Settings applied reactively via .change() — immediate effect.
        # Gradio 6 may deliver these values as list-wrapped payloads; each
        # lambda normalizes with _first() before use.
        autonomous_mode.change(fn=lambda v: set_autonomous(_first(v)), inputs=[autonomous_mode])
        vlm_present.change(fn=lambda v: set_vlm_autonomous(_first(v)), inputs=[vlm_present])
        vlm_retention.change(fn=lambda v: set_vlm_retention_max(int(_first(v))), inputs=[vlm_retention])


        refresh_models.click(
            fn=_refresh_model_choices,
            inputs=[llm_model],
            outputs=[llm_model, model_status, model_info],
        )
        llm_model.change(fn=_format_model_info, inputs=[llm_model], outputs=[model_info])

        # Wire all HITL checkboxes — each calls set_hitl_tool_enabled on change
        from muphrid.graph.hitl import set_hitl_tool_enabled
        for hitl_key, cb in _hitl_checkboxes.items():
            cb.change(
                fn=lambda v, k=hitl_key: set_hitl_tool_enabled(k, bool(_first(v))),
                inputs=[cb],
            )

        # Reactive: when is_streaming flips, toggle the working banner and
        # lock/unlock the textbox in lockstep. Doing this via a .change()
        # listener (rather than threading the streaming flag through every
        # handler signature) keeps the streaming handlers simple — they just
        # flip the flag True on entry and False on exit via .then() chains.
        is_streaming_state.change(
            fn=lambda streaming: (
                gr.update(visible=bool(streaming)),          # working_banner
                gr.update(interactive=not bool(streaming)),  # msg_input
                gr.update(visible=not bool(streaming)),      # start_btn
                gr.update(visible=bool(streaming)),          # stop_btn
            ),
            inputs=[is_streaming_state],
            outputs=[working_banner, msg_input, start_btn, stop_btn],
        )
        proposal_state.change(
            fn=update_approval_controls,
            inputs=[proposal_state, is_streaming_state],
            outputs=[approval_candidate, approval_note, approve_candidate_btn],
        )
        is_streaming_state.change(
            fn=update_approval_controls,
            inputs=[proposal_state, is_streaming_state],
            outputs=[approval_candidate, approval_note, approve_candidate_btn],
        )
        gallery.select(
            fn=select_candidate_from_gallery,
            inputs=[proposal_state, gallery, is_streaming_state],
            outputs=[approval_candidate],
        )

        # Helpers to flip the streaming flag at the start and end of each
        # streaming binding via .then() chains. The async generators
        # themselves don't need to know about the flag — they just run.
        # If a generator errors, Gradio still fires the trailing .then()
        # with the False payload, so the UI never gets stuck "locked".
        _stream_start = lambda: True # noqa: E731
        _stream_end = lambda: False # noqa: E731

        # Start session: apply settings → flip streaming on → stream → flip off
        start_settings = start_btn.click(
            fn=_apply_ui_settings,
            inputs=[
                recursion_limit, max_tools_phase, max_consecutive, max_nudges,
                max_silent_hitl,
                phase_linear, phase_stretch, phase_nonlinear,
                cleanup_runs, prune_analysis,
                llm_model,
            ],
        )
        start_flag = start_settings.then(fn=_stream_start, inputs=None, outputs=[is_streaming_state])
        start_run = start_flag.then(
            fn=start_session,
            inputs=[
                dataset_path, target_name, bortle_input, sqm_input,
                remove_stars_input, notes_input,
                pixel_size, sensor_type, focal_length,
                session_state,
            ],
            outputs=[chatbot, activity, gallery, pool_gallery, variant_pool_state, proposal_state, session_state],
        )
        start_run.then(fn=_stream_end, inputs=None, outputs=[is_streaming_state])

        # User feedback during HITL: lock controls → run handler → unlock.
        send_flag = msg_input.submit(fn=_stream_start, inputs=None, outputs=[is_streaming_state])
        send_run = send_flag.then(
            fn=send_message,
            inputs=[msg_input, chatbot, activity, gallery, pool_gallery, variant_pool_state, proposal_state, session_state],
            outputs=[chatbot, activity, gallery, pool_gallery, variant_pool_state, proposal_state, session_state, msg_input],
        )
        send_run.then(fn=_stream_end, inputs=None, outputs=[is_streaming_state])

        # Bare Approve button is removed — approval is variant-specific via the
        # stable Proposal approval controls above. The proposal-local approval
        # note carries the rationale; chat remains feedback/questions only.
        approve_flag = approve_candidate_btn.click(fn=_stream_start, inputs=None, outputs=[is_streaming_state])
        approve_run = approve_flag.then(
            fn=approve_selected_variant_action,
            inputs=[approval_candidate, approval_note, chatbot, activity, gallery,
                    pool_gallery, variant_pool_state, proposal_state, session_state],
            outputs=[chatbot, activity, gallery, pool_gallery, variant_pool_state,
                     proposal_state, session_state, approval_note],
        )
        approve_run.then(fn=_stream_end, inputs=None, outputs=[is_streaming_state])

        # Resume: apply settings, check diffs, warn if changed
        _apply_inputs = [
            recursion_limit, max_tools_phase, max_consecutive, max_nudges,
            max_silent_hitl,
            phase_linear, phase_stretch, phase_nonlinear,
            cleanup_runs, prune_analysis,
            llm_model,
        ]

        # Sessioni precedenti: dropdown → precompila Thread ID; ↻ ricarica lista.
        sessions_dd.change(
            fn=_on_session_selected,
            inputs=[sessions_dd],
            outputs=[resume_id],
        )
        sessions_refresh_btn.click(
            fn=_refresh_sessions,
            inputs=[],
            outputs=[sessions_dd, sessions_status_md],
        )

        # Resume (with diff-check pre-flight): apply settings → check diffs.
        # The diff-check itself is fast and doesn't stream, so we don't lock
        # controls for it. The actual stream happens on confirm.
        resume_flag = resume_btn.click(fn=_apply_ui_settings, inputs=_apply_inputs).then(
            fn=_stream_start, inputs=None, outputs=[is_streaming_state],
        )
        resume_run = resume_flag.then(
            fn=_check_resume_diffs,
            inputs=[resume_id, chatbot, activity, gallery, pool_gallery, variant_pool_state, proposal_state, session_state],
            outputs=[chatbot, activity, gallery, pool_gallery, variant_pool_state, proposal_state, session_state, confirm_resume_btn],
        )
        resume_run.then(fn=_stream_end, inputs=None, outputs=[is_streaming_state])

        # Confirm Resume: lock controls → stream → unlock.
        confirm_flag = confirm_resume_btn.click(fn=_apply_ui_settings, inputs=_apply_inputs).then(
            fn=_stream_start, inputs=None, outputs=[is_streaming_state],
        )
        confirm_run = confirm_flag.then(
            fn=resume_session,
            inputs=[resume_id, chatbot, activity, gallery, pool_gallery, variant_pool_state, proposal_state, session_state],
            outputs=[chatbot, activity, gallery, pool_gallery, variant_pool_state, proposal_state, session_state],
        )
        confirm_run.then(fn=_stream_end, inputs=None, outputs=[is_streaming_state])
        
        stop_btn.click(
            fn=stop_session,
            inputs=[chatbot, session_state],
            outputs=[chatbot, is_streaming_state, resume_id, sessions_dd, sessions_status_md],
            cancels=[start_run, send_run, approve_run, resume_run, confirm_run],
        )

        # Initialize async resources on app load
        app.load(fn=_init_async_resources)

    return app


# ── Entry point ──────────────────────────────────────────────────────────────


def main():
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    app = build_app()
    app.queue()
    # Merge build_app's component-level CSS (e.g. the working-banner pulse
    # animation) with main()'s layout CSS. In Gradio 6.0+, css MUST be
    # passed to launch() — the gr.Blocks(css=...) constructor parameter
    # was removed.
    layout_css = """
        .gradio-container { max-width: 100% !important; padding: 0 0.5rem !important; margin: 0 !important; }
        .main { max-width: 100% !important; }
        .contain { max-width: 100% !important; }
    """
    component_css = getattr(app, "_muphrid_css", "") or ""
    
    import threading, webbrowser
    threading.Timer(2, webbrowser.open, args=["http://127.0.0.1:7860/?__theme=dark"]).start()
    app.launch(
        inbrowser=False,
        theme=gr.themes.Soft(primary_hue="blue"),
        allowed_paths=["/"], # datasets can be anywhere on disk
        css=layout_css + "\n" + component_css,
    )


if __name__ == "__main__":
    main()
