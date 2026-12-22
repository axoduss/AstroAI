"""Folder picker helper for the Gradio UI.

Opens a native folder-selection dialog (tkinter, no extra dependencies) and
returns the chosen path as a string. Returns "" when the user cancels or the
dialog cannot be opened, so the Gradio textbox is never fed a None value.

The dialog runs in a transient, always-on-top root window: without
`attributes('-topmost', True)` the picker opens BEHIND the browser window on
Windows and looks like the button did nothing.
"""

from __future__ import annotations

import logging
import sys

logger = logging.getLogger(__name__)


from pathlib import Path


def pick_folder(current: str | None = None) -> str:
    """Open a native folder dialog and return the selected path ('' if cancelled).

    `current` is the textbox value: if it exists on disk the dialog starts
    there, otherwise it falls back to the home directory.
    """
    try:
        import tkinter as tk
        from tkinter import filedialog

        initial = current if current and Path(current).exists() else str(Path.home())

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            chosen = filedialog.askdirectory(title="Seleziona la cartella del dataset", initialdir=initial)
        finally:
            root.destroy()
        return chosen or ""
    except Exception as e:  # headless environments, missing display, etc.
        logger.warning(f"folder dialog unavailable (non-fatal): {e}")
        return ""


if __name__ == "__main__":
    # Run as a separate process by the Gradio UI: print the chosen path to
    # stdout so the caller can capture it via subprocess.run(...).capture_output.
    chosen = pick_folder(sys.argv[1] if len(sys.argv) > 1 else None)
    # Print only when a folder was chosen: an empty stdout (no newline) is the
    # convention for "cancelled" that the caller's test suite checks for.
    if chosen:
        print(chosen)
