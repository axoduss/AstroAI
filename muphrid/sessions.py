"""
Session-index helpers shared by the CLI and Gradio surfaces.

Each run produces a thread_id (a UUID-style slug) and a working_dir on disk.
The sessions index at ~/.muphrid/sessions.json maps thread_id → working_dir
so a later resume — from either CLI or Gradio — can recover the run's
location without the user having to remember it.

Both surfaces register sessions when starting a new run, and look them up
when resuming. Keeping the helpers in a shared module avoids the CLI
having to import gradio_app (which would pull in gradio as a dependency).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


_SESSIONS_INDEX = Path.home() / ".muphrid" / "sessions.json"

# Percorso stabile e assoluto del DB dei checkpoint: sempre ancorato sotto
# ~/.muphrid (la stessa directory dell'indice sessioni), indipendente dalla
# directory di lavoro corrente. Prima della fix il letterale "checkpoints.db"
# relativo faceva sparire DB e sessioni avviando l'app da un'altra cartella.
_CHECKPOINT_DB_PATH = Path.home() / ".muphrid" / "checkpoints.db"


def checkpoint_db_path() -> str:
    """Return the absolute, stable checkpoint DB path (creating ~/.muphrid)."""
    _CHECKPOINT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return str(_CHECKPOINT_DB_PATH)


def migrate_legacy_checkpoint_db(legacy_path: str | Path | None = None) -> bool:
    """Move a legacy cwd-relative checkpoints.db into ~/.muphrid.

    Older versions stored the DB with the relative literal "checkpoints.db",
    so its location depended on the directory the app was launched from.
    If that legacy file exists (default: ./checkpoints.db) and no DB exists
    yet at the new stable path, copy it there (plus -wal/-shm sidecars if
    present) and log the operation. Never raises, never overwrites an
    existing new-path DB. Returns True if a migration happened.
    """
    import shutil

    if legacy_path is None:
        legacy_path = Path.cwd() / "checkpoints.db"
    legacy = Path(legacy_path)
    try:
        if not legacy.is_file():
            return False
        new = Path(checkpoint_db_path())
        if new.exists():
            logger.info(
                "Vecchio checkpoints.db trovato in %s ma il nuovo esiste già "
                "in %s: nessuna migrazione (il vecchio resta intatto).",
                legacy, new,
            )
            return False
        new.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(legacy, new)
        for sidecar in ("-wal", "-shm"):
            side = Path(str(legacy) + sidecar)
            if side.is_file():
                shutil.copy2(side, Path(str(new) + sidecar))
        logger.info(
            "Migrato il vecchio checkpoints.db da %s a %s: le sessioni "
            "precedenti restano disponibili avviando l'app da qualsiasi "
            "cartella.", legacy, new,
        )
        return True
    except OSError as e:
        logger.warning("Migrazione checkpoints.db saltata (non bloccante): %s", e)
        return False


def register_session(thread_id: str, working_dir: str) -> None:
    """Record a thread_id → working_dir mapping for later resume lookup.

    Idempotent: re-registering the same thread updates the path. The
    index file is created on first call.
    """
    _SESSIONS_INDEX.parent.mkdir(parents=True, exist_ok=True)
    index: dict = {}
    if _SESSIONS_INDEX.exists():
        try:
            index = json.loads(_SESSIONS_INDEX.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Failed to read sessions index %s: %s", _SESSIONS_INDEX, e)
            return
    index[thread_id] = working_dir
    tmp = _SESSIONS_INDEX.with_suffix(".tmp")
    # ensure_ascii=False appartiene a json.dumps, non a Path.write_text:
    # passato come kwarg di write_text è un TypeError (crash su Windows).
    tmp.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(_SESSIONS_INDEX)


def lookup_session_dir(thread_id: str) -> str | None:
    """Return the working_dir registered for a thread_id, or None."""
    if not _SESSIONS_INDEX.exists():
        return None
    try:
        index = json.loads(_SESSIONS_INDEX.read_text(encoding="utf-8"))
        return index.get(thread_id)
    except (json.JSONDecodeError, OSError):
        return None


# ── Checkpoint DB pruning ─────────────────────────────────────────────────────

# ── Previous-runs cleanup ─────────────────────────────────────────────────────

def cleanup_previous_runs(
    runs_dir: str | "os.PathLike[str]",
    current_thread_id: str,
    keep: int = 2,
    max_attempts: int = 3,
) -> dict:
    """Remove old run directories under runs/, centralising the policy.

    Policy (single source of truth — both the RAW and the FITS ingest paths
    call this; they MUST NOT re-implement the env check or the deletion loop):

    - CLEANUP_PREVIOUS_RUNS env var, checked ONCE here (default: true).
      A falsy value ("false", "0", "no") → no deletion at all.
    - Never deletes the current run directory (current_thread_id).
    - Keeps the `keep` most recently modified run directories besides the
      current one, so hours of processing are not lost to a mistyped
      thread_id or a shared root.
    - Deletion failure is NON-FATAL: logs a warning and continues. The
      ingest must never die because housekeeping could not remove a folder.

    Never raises: on catastrophic problems (runs_dir unreadable) returns a
    status dict with `ok=False` so callers can surface it in their summary.
    """
    import shutil
    import time

    status: dict = {
        "ok": False, "enabled": True, "removed": [], "skipped": [],
        "protected": [current_thread_id], "error": None,
    }
    raw = os.environ.get("CLEANUP_PREVIOUS_RUNS", "true").strip().lower()
    if raw in ("false", "0", "no", "off"):
        status["enabled"] = False
        status["ok"] = True
        return status

    from pathlib import Path as _P
    runs = _P(runs_dir)
    if not runs.exists():
        status["ok"] = True
        return status

    try:
        candidates = [d for d in runs.iterdir() if d.is_dir()]
    except OSError as e:
        status["error"] = f"runs-dir-unreadable: {e}"
        logger.warning("cleanup_previous_runs: %s", status["error"])
        return status

    # Protect the current run and the `keep` most recent others (by mtime)
    others = sorted(
        (d for d in candidates if d.name != current_thread_id),
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    keep_names = {d.name for d in others[: max(0, int(keep))]}
    status["protected"].extend(sorted(keep_names))

    for item in others:
        if item.name in keep_names:
            status["skipped"].append(item.name)
            continue
        for attempt in range(max_attempts):
            try:
                shutil.rmtree(item)
                status["removed"].append(item.name)
                break
            except OSError:
                # Windows: file open in another app; macOS: Spotlight indexing
                time.sleep(0.5)
        else:
            logger.warning(
                "cleanup_previous_runs: impossibile rimuovere %s dopo %d "
                "tentativi (file aperto o bloccato?) — ingest proseguito",
                item, max_attempts,
            )
            status["skipped"].append(item.name)

    status["ok"] = True
    if status["removed"]:
        logger.info(
            "cleanup_previous_runs: eliminate %d run precedenti: %s",
            len(status["removed"]), status["removed"],
        )
    return status


def prune_checkpoint_threads(
    db_path: str = "checkpoints.db",
    keep: int = 10,
    protect: tuple = (),
    vacuum: bool = True,
) -> dict:
    """Prune old LangGraph threads from the checkpoint DB.

    AsyncSqliteSaver writes a full-state checkpoint per super-step and never
    compacts: with a fresh thread_id per session the DB grows forever. This
    keeps the `keep` most recent threads (by last checkpoint rowid) plus any
    ids in `protect` (never delete the current thread), deletes the rest from
    the checkpoints / checkpoint_blobs / checkpoint_writes tables and runs
    VACUUM to give the space back to the filesystem.

    Fully self-contained synchronous sqlite3, never raises: any problem
    (DB missing, empty, corrupted) returns a status dict instead of
    crashing the caller. Call it at startup, before any session exists,
    so there is no in-flight thread to protect.
    """
    from pathlib import Path as _P
    import sqlite3

    status = {"ok": False, "deleted": 0, "kept": 0, "vacuumed": False, "error": None}
    p = _P(db_path)
    if not p.exists():
        status["error"] = "db-missing"
        return status
    try:
        conn = sqlite3.connect(str(p))
        try:
            rows = conn.execute(
                "SELECT thread_id, MAX(rowid) AS last_row "
                "FROM checkpoints GROUP BY thread_id "
                "ORDER BY last_row DESC"
            ).fetchall()
        except sqlite3.DatabaseError:
            conn.close()
            status["error"] = "db-unreadable"
            return status
        if not rows:
            conn.close()
            status["ok"] = True
            return status
        protected = set(protect)
        keep_ids = [r[0] for r in rows[:max(0, int(keep))] if r[0]]
        doomed = [r[0] for r in rows if r[0] and r[0] not in keep_ids and r[0] not in protected]
        before = p.stat().st_size
        for tid in doomed:
            for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes"):
                try:
                    conn.execute(f"DELETE FROM {table} WHERE thread_id = ?", (tid,))
                except sqlite3.DatabaseError:
                    pass
            conn.commit()
            status["deleted"] += 1
        status["kept"] = len(rows) - status["deleted"]
        if vacuum and doomed:
            try:
                conn.execute("VACUUM")
                status["vacuumed"] = True
            except sqlite3.DatabaseError:
                pass
        conn.close()
        after = p.stat().st_size
        status["size_before"] = before
        status["size_after"] = after
        status["ok"] = True
        logger.info(
            "prune_checkpoint_threads: eliminati %d thread vecchi, %d conservati "
            "(DB: %d → %d byte, vacuum=%s)",
            status["deleted"], status["kept"], before, after, status["vacuumed"],
        )
    except (sqlite3.DatabaseError, OSError) as e:
        status["error"] = str(e)[:200]
        logger.error("prune_checkpoint_threads: pulizia non riuscita (%s)", status["error"])
    return status

