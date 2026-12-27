"""
FITS header equipment reader (read-only, descriptive).

Powers the "Attrezzatura (override metadati)" panel in the Gradio UI: when
the user picks a dataset, the first FITS file found under it is read with
astropy.io.fits and its acquisition parameters are shown as a descriptive
summary. Values shown here are informational only — the manual override
fields in the same panel still win at ingest time (they are passed to
ingest_dataset as override kwargs, which take priority over headers).

Design rules (never crash the UI):
  - No FITS file found → dict of None values.
  - Keyword missing → None for that field.
  - EXPTIME falls back to EXPOSURE (ASIAIR-style datasets).
  - Any read error is logged and swallowed; extraction returns None fields.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

FITS_SUFFIXES = {".fits", ".fit", ".fts"}

_KEYS = {
    "camera": ("INSTRUME", "INSTRUMENT"),
    "focal_len": ("FOCALLEN", "FOCALLENMM", "FocalLength"),
    "focal_ratio": ("FOCRATIO", "F-RATIO", "APERTURE-F"),
    "iso": ("ISO",),
    "gain": ("GAIN",),
    "egain": ("EGAIN",),
    "exptime": ("EXPTIME", "EXPOSURE", "EXPOSURETIME"),
    "pixel_size": ("XPIXSZ", "PIXSZ1"),
    "pixel_size_y": ("YPIXSZ", "PIXSZ2"),
    "bayerpat": ("BAYERPAT",),
    "ccd_temp": ("CCD-TEMP", "CCDTEMP"),
}


def _first_fits_path(dataset_path: str | None, max_depth: int = 3, max_entries: int = 200) -> Path | None:
    """First FITS file under dataset_path (bounded scan, skipping runs/), or None."""
    if not dataset_path:
        return None
    root = Path(dataset_path)
    if not root.is_dir():
        return None
    import os
    seen = 0
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            rel = Path(dirpath).relative_to(root)
            depth = len(rel.parts)
            # Skip generated run outputs and cap traversal depth
            dirnames[:] = sorted(d for d in dirnames if d != "runs") if depth < max_depth else []
            for name in sorted(filenames):
                seen += 1
                if seen > max_entries:
                    return None
                p = Path(dirpath) / name
                if p.suffix.lower() in FITS_SUFFIXES and p.is_file():
                    return p
    except OSError as e:
        logger.warning("Cannot scan dataset dir %s: %s", dataset_path, e)
    return None


def extract_fits_equipment(dataset_path: str | None) -> dict:
    """
    Read acquisition parameters from the first FITS file under dataset_path.

    Returns {camera, focal_len, focal_ratio, iso, gain, egain, exptime,
    pixel_size, pixel_size_y, bayerpat, ccd_temp} — None for anything
    missing or unreadable. Never raises.
    """
    result = {k: None for k in _KEYS}
    path = _first_fits_path(dataset_path)
    if path is None:
        return result
    try:
        from astropy.io import fits as astropy_fits
        with astropy_fits.open(str(path)) as hdul:
            header = dict(hdul[0].header)
        for field, keys in _KEYS.items():
            for key in keys:
                value = header.get(key)
                if value is None or (isinstance(value, str) and not value.strip()):
                    continue
                if field in ("camera", "bayerpat"):
                    result[field] = str(value).strip()
                else:
                    try:
                        result[field] = float(value)
                    except (TypeError, ValueError):
                        result[field] = str(value).strip()
                break
    except Exception as e:
        logger.warning("FITS equipment read failed on %s: %s", path, e)
        return {k: None for k in _KEYS}
    return result


def _fmt_num(value, unit: str = "", decimals: int | None = None) -> str:
    if value is None:
        return "non presente"
    if isinstance(value, str):
        return value
    if decimals is not None:
        return f"{value:.{decimals}f}{unit}"
    return f"{value:g}{unit}"


def format_equipment_md(info: dict | None) -> str:
    """
    Format extraction result as markdown for the Attrezzatura panel.
    Empty/None info → 'dati non disponibili' prompt, never an exception.
    """
    if not info or all(v is None for v in info.values()):
        return (
            "**Attrezzatura rilevata (header FITS)**\n\n"
            "*dati non disponibili*"
        )
    lines = ["**Attrezzatura rilevata (header FITS)**", ""]
    cam = info.get("camera") or "non presente"
    lines.append(f"- **Camera/strumento:** {cam}")
    fl = info.get("focal_len")
    fr = info.get("focal_ratio")
    if fl is not None and fr is not None:
        fr_txt = fr if isinstance(fr, str) else f"f/{fr:g}"
        lines.append(f"- **Lunghezza focale:** {_fmt_num(fl, ' mm')} ({fr_txt})")
    else:
        lines.append(f"- **Lunghezza focale:** {_fmt_num(fl, ' mm')}")
    if info.get("iso") is not None:
        lines.append(f"- **ISO:** {_fmt_num(info.get('iso'), decimals=0)}")
    if info.get("gain") is not None:
        gain_line = f"- **Gain:** {_fmt_num(info.get('gain'), decimals=0)}"
        if info.get("egain") is not None:
            gain_line += f" (EGAIN {_fmt_num(info.get('egain'))} e-/ADU)"
        lines.append(gain_line)
    lines.append(f"- **Tempo di scatto:** {_fmt_num(info.get('exptime'), ' s', decimals=1)}")
    px = info.get("pixel_size")
    px_y = info.get("pixel_size_y")
    if px is not None:
        if px_y is not None and px_y != px:
            lines.append(f"- **Sensore:** pixel {_fmt_num(px, ' µm')} × {_fmt_num(px_y, ' µm')}")
        else:
            lines.append(f"- **Sensore:** pixel {_fmt_num(px, ' µm')}")
    else:
        lines.append("- **Sensore:** pixel non presente")
    if info.get("bayerpat"):
        lines.append(f"- **Bayer pattern:** {info['bayerpat']}")
    if info.get("ccd_temp") is not None:
        lines.append(f"- **CCD temp:** {_fmt_num(info.get('ccd_temp'), ' °C', decimals=1)}")
    return "\n".join(lines)
