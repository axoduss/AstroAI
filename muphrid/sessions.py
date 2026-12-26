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
from pathlib import Path

logger = logging.getLogger(__name__)


_SESSIONS_INDEX = Path.home() / ".muphrid" / "sessions.json"


def register_session(thread_id: str, working_dir: str) -> None:
    """Record a thread_id → working_dir mapping for later resume lookup.

    Idempotent: re-registering the same thread updates the path. The
    index file is created on first call.
    """
    _SESSIONS_INDEX.parent.mkdir(parents=True, exist_ok=True)
    index: dict = {}
    if _SESSIONS_INDEX.exists():
        try:
            index = json.loads(_SESSIONS_INDEX.read_text())
        except (json.JSONDecodeError, OSError):
            pass
    index[thread_id] = working_dir
    _SESSIONS_INDEX.write_text(json.dumps(index, indent=2))


def lookup_session_dir(thread_id: str) -> str | None:
    """Return the working_dir registered for a thread_id, or None."""
    if not _SESSIONS_INDEX.exists():
        return None
    try:
        index = json.loads(_SESSIONS_INDEX.read_text())
        return index.get(thread_id)
    except (json.JSONDecodeError, OSError):
        return None


# ── Checkpoint DB pruning ─────────────────────────────────────────────────────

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

