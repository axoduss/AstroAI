"""
catalog

Offline local catalog of popular astrophotography targets with J2000
coordinates (accuracy ~0.01°, from public catalogs). Powers:

  - the Target dropdown in the Gradio app (suggestions while typing,
    free text still allowed via allow_custom_value=True),
  - the real-time coordinate preview under the Target field,
  - the automatic target proposal read from the dataset's FITS headers
    (OBJECT/OBJNAME/TARGET, or CRVAL1/CRVAL2 matched to the nearest
    catalog entry).

Nothing here replaces the online SIMBAD resolution in
muphrid.equipment.resolve_target_coords — it only makes the GUI smarter
and gives an offline fallback for display. Free-form names that are not
in the catalog are always accepted and resolved online as before.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path

logger = logging.getLogger(__name__)

# {name: {"ra_hours": float, "dec_deg": float, "aliases": [str, ...]}}
TARGET_CATALOG: dict[str, dict] = {}


# ── Messier 1-110 ──────────────────────────────────────────────────────────────

_MESSIER: list[tuple[str, float, float, list[str]]] = [
    ("M1", 5.575, 22.02, ["Crab Nebula"]),
    ("M2", 21.558, -0.82, []),
    ("M3", 13.703, 28.38, []),
    ("M4", 16.393, -26.53, []),
    ("M5", 15.310, 2.08, []),
    ("M6", 17.668, -32.22, ["Butterfly Cluster"]),
    ("M7", 17.898, -34.79, ["Ptolemy Cluster"]),
    ("M8", 18.061, -24.38, ["Lagoon Nebula"]),
    ("M9", 17.328, -18.52, []),
    ("M10", 16.956, -4.10, []),
    ("M11", 18.851, -6.27, ["Wild Duck Cluster"]),
    ("M12", 16.790, -1.95, []),
    ("M13", 16.695, 36.46, ["Hercules Cluster", "Great Globular Cluster in Hercules"]),
    ("M14", 17.623, -3.25, []),
    ("M15", 21.500, 12.17, []),
    ("M16", 18.315, -13.79, ["Eagle Nebula"]),
    ("M17", 18.345, -16.17, ["Omega Nebula", "Swan Nebula"]),
    ("M18", 18.312, -17.03, []),
    ("M19", 17.042, -26.27, []),
    ("M20", 18.038, -23.03, ["Trifid Nebula"]),
    ("M21", 18.083, -22.50, []),
    ("M22", 18.606, -23.90, []),
    ("M23", 17.958, -18.99, []),
    ("M24", 18.28, -18.42, ["Sagittarius Star Cloud"]),
    ("M25", 18.505, -19.15, []),
    ("M26", 18.483, -9.40, []),
    ("M27", 19.986, 22.72, ["Dumbbell Nebula"]),
    ("M28", 18.411, -24.87, []),
    ("M29", 20.399, 38.52, []),
    ("M30", 21.664, -23.18, []),
    ("M31", 0.712, 41.27, ["Andromeda Galaxy", "Andromeda"]),
    ("M32", 0.715, 40.53, []),
    ("M33", 1.564, 30.66, ["Triangulum Galaxy"]),
    ("M34", 2.691, 42.47, []),
    ("M35", 6.145, 24.33, []),
    ("M36", 5.594, 34.14, []),
    ("M37", 5.856, 32.55, []),
    ("M38", 5.478, 35.85, []),
    ("M39", 21.586, 48.43, []),
    ("M40", 12.383, 55.45, ["Winnecke 4"]),
    ("M41", 6.760, -20.75, []),
    ("M42", 5.588, -5.39, ["Orion Nebula"]),
    ("M43", 5.609, -5.27, ["De Mairan's Nebula"]),
    ("M44", 8.673, 19.67, ["Beehive Cluster", "Praesepe"]),
    ("M45", 3.783, 24.12, ["Pleiades", "Seven Sisters"]),
    ("M46", 7.695, -14.82, []),
    ("M47", 7.617, -14.49, []),
    ("M48", 8.239, -5.43, []),
    ("M49", 12.496, 8.00, []),
    ("M50", 7.027, -8.38, []),
    ("M51", 13.498, 47.20, ["Whirlpool Galaxy"]),
    ("M52", 23.399, 61.59, []),
    ("M53", 13.216, 18.17, []),
    ("M54", 18.922, -30.48, []),
    ("M55", 19.664, -30.96, []),
    ("M56", 19.286, 30.18, []),
    ("M57", 18.893, 33.03, ["Ring Nebula"]),
    ("M58", 12.622, 11.82, []),
    ("M59", 12.687, 11.65, []),
    ("M60", 12.727, 11.55, []),
    ("M61", 12.375, 4.47, []),
    ("M62", 17.011, -30.11, []),
    ("M63", 13.262, 42.03, ["Sunflower Galaxy"]),
    ("M64", 12.573, 21.68, ["Black Eye Galaxy"]),
    ("M65", 11.315, 13.09, []),
    ("M66", 11.336, 12.99, []),
    ("M67", 8.855, 11.81, []),
    ("M68", 12.651, -26.74, []),
    ("M69", 18.511, -32.38, []),
    ("M70", 18.712, -32.30, []),
    ("M71", 19.899, 18.78, []),
    ("M72", 22.100, -12.54, []),
    ("M73", 22.113, -12.63, []),
    ("M74", 1.610, 15.78, ["Phantom Galaxy"]),
    ("M75", 20.100, -21.92, []),
    ("M76", 1.706, 51.35, ["Little Dumbbell Nebula"]),
    ("M77", 2.712, -0.01, []),
    ("M78", 5.783, 0.08, []),
    ("M79", 5.408, -24.52, []),
    ("M80", 16.281, -22.98, []),
    ("M81", 9.926, 69.07, ["Bode's Galaxy"]),
    ("M82", 9.927, 69.68, ["Cigar Galaxy"]),
    ("M83", 13.602, -29.87, ["Southern Pinwheel Galaxy"]),
    ("M84", 12.416, 12.89, []),
    ("M85", 12.445, 18.18, []),
    ("M86", 12.428, 12.95, []),
    ("M87", 12.514, 12.39, ["Virgo A"]),
    ("M88", 12.542, 14.42, []),
    ("M89", 12.596, 12.56, []),
    ("M90", 12.621, 13.16, []),
    ("M91", 12.577, 14.50, []),
    ("M92", 17.285, 43.14, []),
    ("M93", 7.732, -23.86, []),
    ("M94", 12.849, 41.12, []),
    ("M95", 10.744, 11.70, []),
    ("M96", 10.779, 11.82, []),
    ("M97", 11.242, 55.02, ["Owl Nebula"]),
    ("M98", 12.223, 14.90, []),
    ("M99", 12.312, 14.42, []),
    ("M100", 12.375, 15.82, []),
    ("M101", 14.055, 54.35, ["Pinwheel Galaxy"]),
    ("M102", 15.107, 55.76, ["Spindle Galaxy"]),  # NGC 5866 interpretation
    ("M103", 1.567, 60.70, []),
    ("M104", 12.664, -11.62, ["Sombrero Galaxy"]),
    ("M105", 10.799, 12.59, []),
    ("M106", 12.315, 47.30, []),
    ("M107", 16.535, -3.20, []),
    ("M108", 11.185, 55.67, []),
    ("M109", 12.033, 55.35, []),
    ("M110", 0.677, 55.73, []),
]

# ── Famous NGC / IC objects ────────────────────────────────────────────────────

_NGC_IC: list[tuple[str, float, float, list[str]]] = [
    ("NGC 104", 0.411, -72.08, ["47 Tucanae", "47 Tuc"]),
    ("NGC 253", 0.789, -25.29, ["Sculptor Galaxy", "Silver Coin Galaxy"]),
    ("NGC 281", 0.887, 56.62, ["Pacman Nebula"]),
    ("NGC 869", 2.325, 57.14, ["h Persei", "Double Cluster", "Chi Persei"]),
    ("IC 434", 5.683, -2.46, ["Horsehead Nebula", "Barnard 33", "B33"]),
    ("NGC 1499", 4.044, 36.61, ["California Nebula"]),
    ("NGC 2237", 6.411, 5.05, ["Rosette Nebula"]),
    ("NGC 2244", 6.538, 5.05, ["Rosette Cluster"]),
    ("NGC 2264", 6.679, 9.87, ["Christmas Tree Cluster", "Cone Nebula"]),
    ("NGC 2392", 7.485, 20.91, ["Eskimo Nebula", "Clown Face Nebula"]),
    ("NGC 2403", 7.606, 65.72, []),
    ("NGC 2903", 9.542, 21.50, []),
    ("NGC 3372", 10.752, -59.87, ["Carina Nebula", "Eta Carinae Nebula"]),
    ("NGC 4565", 12.607, 25.99, ["Needle Galaxy"]),
    ("NGC 5128", 13.425, -43.02, ["Centaurus A"]),
    ("NGC 5139", 13.446, -47.48, ["Omega Centauri"]),
    ("NGC 6543", 17.976, 66.63, ["Cat's Eye Nebula"]),
    ("NGC 6960", 20.771, 30.73, ["Veil Nebula West"]),
    ("NGC 6992", 20.941, 31.73, ["Veil Nebula", "Network Nebula"]),
    ("NGC 7000", 20.983, 44.33, ["North America Nebula"]),
    ("NGC 7293", 22.494, -20.84, ["Helix Nebula", "Eye of God"]),
    ("NGC 7635", 23.346, 61.22, ["Bubble Nebula"]),
    ("NGC 891", 2.376, 42.35, ["Silver Sliver Galaxy"]),
]

for _name, _ra, _dec, _aliases in _MESSIER + _NGC_IC:
    TARGET_CATALOG[_name] = {"ra_hours": _ra, "dec_deg": _dec, "aliases": _aliases}

# Frequently shot first in the dropdown
POPULAR_TARGETS: list[str] = [
    "M31", "M42", "M45", "M13", "M51", "M27", "M57", "M101", "M81", "M82",
    "M33", "M104", "M8", "M16", "M17", "M20", "M97", "M1", "M64", "M63",
    "M106", "M78", "M15", "M92", "NGC 7000", "NGC 6992", "IC 434",
    "NGC 2237", "NGC 7293", "NGC 869",
]

# ── Lookup / suggestion helpers ────────────────────────────────────────────────

_FITS_EXTS = {".fits", ".fit", ".fts"}

def _find_fits_files(
    root: Path, max_files: int, max_depth: int = 3, max_dirs: int = 200
) -> list[Path]:
    """
    Bounded, sorted depth-first search for FITS files. Stops as soon as
    max_files are found, never descends deeper than max_depth and never
    visits more than max_dirs directories — so a path like 'C:\\' cannot
    trigger a full-disk scan.
    """
    found: list[Path] = []
    stack: list[tuple[Path, int]] = [(root, 0)]
    visited = 0
    while stack and len(found) < max_files and visited < max_dirs:
        directory, depth = stack.pop()
        visited += 1
        try:
            entries = sorted(directory.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        subdirs: list[Path] = []
        for entry in entries:
            try:
                if entry.is_file():
                    if entry.suffix.lower() in _FITS_EXTS:
                        found.append(entry)
                        if len(found) >= max_files:
                            break
                elif entry.is_dir() and depth < max_depth:
                    subdirs.append(entry)
            except OSError:
                continue
        stack.extend(reversed(subdirs))  # keep alphabetical visiting order
    return found


def _normalize(s: str) -> str:
    """Lowercase, strip accents/punctuation, collapse whitespace. 'm-31' → 'm31'."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def _build_alias_index() -> dict[str, str]:
    idx: dict[str, str] = {}
    for name, entry in TARGET_CATALOG.items():
        idx[_normalize(name)] = name
        for alias in entry.get("aliases", []):
            idx.setdefault(_normalize(alias), name)
    return idx


_alias_index: dict[str, str] = _build_alias_index()


def lookup(name: str) -> dict | None:
    """
    Resolve a target name (catalog designation or common alias, any casing)
    to its catalog entry. Returns None when the name is not in the catalog —
    the caller then falls back to free text / online resolution.
    """
    if not name or not name.strip():
        return None
    return TARGET_CATALOG.get(_alias_index.get(_normalize(name), ""))


def resolve_coords(name: str) -> tuple[float, float] | None:
    """(ra_hours, dec_deg) for a known target, else None."""
    entry = lookup(name)
    if entry is None:
        return None
    return entry["ra_hours"], entry["dec_deg"]


def suggest(prefix: str, limit: int = 12) -> list[str]:
    """
    Suggestions for a partial name ('m3', 'orion', 'nebu'), popular first.
    Matches against designations, aliases and coordinates-free name parts.
    """
    query = _normalize(prefix or "")
    if not query:
        return list(POPULAR_TARGETS)
    scored: list[tuple[int, int, str]] = []  # (score, popular_rank, name)
    for rank, name in enumerate(POPULAR_TARGETS):
        entry = TARGET_CATALOG[name]
        keys = [name] + entry.get("aliases", [])
        for key in keys:
            k = _normalize(key)
            if k == query:
                scored.append((0, rank, name))
                break
            if k.startswith(query):
                scored.append((1, rank, name))
                break
            if query in k:
                scored.append((2, rank, name))
                break
    if len(scored) < limit:
        for name, entry in TARGET_CATALOG.items():
            if name in POPULAR_TARGETS:
                continue
            keys = [name] + entry.get("aliases", [])
            for key in keys:
                k = _normalize(key)
                if k == query or k.startswith(query) or query in k:
                    scored.append((3, 999, name))
                    break
            if len(scored) >= limit * 3:
                break
    seen: set[str] = set()
    out: list[str] = []
    for _, _, name in sorted(scored):
        if name not in seen:
            seen.add(name)
            out.append(name)
        if len(out) >= limit:
            break
    return out


def coords_preview(name: str) -> str:
    """Human-readable coordinate line for a known target, or ''."""
    coords = resolve_coords(name)
    if coords is None:
        return ""
    ra_h, dec = coords
    ra_deg = ra_h * 15.0
    sign = "+" if dec >= 0 else "-"
    ra_hh = int(ra_h)
    ra_mm = (ra_h - ra_hh) * 60.0
    dec_dd = abs(int(dec))
    dec_mm = (abs(dec) - dec_dd) * 60.0
    return (
        f"Coordinate note (J2000): RA {ra_hh:02d}h {ra_mm:04.1f}m "
        f"({ra_deg:.2f}°), Dec {sign}{dec_dd:02d}° {dec_mm:04.1f}'"
    )


def object_name_from_fits_header(header: dict) -> str | None:
    """
    Try common FITS target-name keywords (OBJECT/OBJNAME/TARGET/OBJCT)
    and return a known catalog name, or None. Case-insensitive on values
    via the alias index (handles 'm31', 'M 31', 'orion nebula', ...).
    """
    for key in ("OBJECT", "OBJNAME", "TARGET", "OBJCT", "ROBJNAME"):
        raw = header.get(key)
        if isinstance(raw, str) and raw.strip():
            entry_name = _alias_index.get(_normalize(raw))
            if entry_name:
                return entry_name
    return None


def name_from_coords(ra_deg: float | None, dec_deg: float | None) -> str | None:
    """
    Nearest catalog entry within 0.5° of the given J2000 decimal degrees
    (RA in degrees). Used to suggest a target from CRVAL1/CRVAL2.
    """
    if ra_deg is None or dec_deg is None:
        return None
    best: tuple[float, str] | None = None
    for name, entry in TARGET_CATALOG.items():
        dra = (ra_deg / 15.0 - entry["ra_hours"]) * 15.0
        dra = ((dra + 180.0) % 360.0) - 180.0
        ddec = dec_deg - entry["dec_deg"]
        dist = (dra * dra + ddec * ddec) ** 0.5  # planar approx, deg
        if best is None or dist < best[0]:
            best = (dist, name)
    if best is not None and best[0] <= 0.5:
        return best[1]
    return None


def suggest_target_from_dataset(dataset_path: str | Path, max_files: int = 12) -> str | None:
    """
    Read the first few FITS frames of a dataset and suggest a target:
    1) OBJECT/OBJNAME/TARGET header matched to the catalog,
    2) CRVAL1/CRVAL2 matched to the nearest catalog entry within 0.5°.
    Returns None when nothing matches — never raises.
    """
    try:
        root = Path(dataset_path)
        if not root.exists():
            return None
        if root.is_file():
            files = [root] if root.suffix.lower() in _FITS_EXTS else []
        else:
            files = _find_fits_files(root, max_files)
    except Exception:
        return None
    if not files:
        return None

    try:
        from astropy.io import fits as astropy_fits
    except Exception:
        return None

    for f in files:
        try:
            with astropy_fits.open(str(f)) as hdul:
                header = dict(hdul[0].header)
        except Exception as exc:
            logger.debug("FITS header read failed for %s: %s", f, exc)
            continue
        name = object_name_from_fits_header(header)
        if name:
            return name
        try:
            crval1 = header.get("CRVAL1")
            crval2 = header.get("CRVAL2")
            if isinstance(crval1, (int, float)) and isinstance(crval2, (int, float)):
                guess = name_from_coords(float(crval1), float(crval2))
                if guess:
                    return guess
        except Exception as exc:
            logger.debug("Coordinate-based name guess failed for %s: %s", f, exc)
            continue
    return None