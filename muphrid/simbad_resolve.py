"""Robust SIMBAD name resolution: network-error vs not-found distinction,
retry with backoff, persistent cache, curated fallback for famous Messier objects."""
from __future__ import annotations

import json
import time
from pathlib import Path

CACHE_PATH = Path.home() / ".muphrid" / "target_cache.json"

# Curated J2000 coordinates for famous targets. HARD-CODED, VERIFY before
# relying on them for precision work. Used ONLY when SIMBAD is unreachable
# AND the object is in this list.
FALLBACK_COORDS: dict[str, dict[str, float]] = {
    "M31": {"ra": 10.6847, "dec": 41.2691},      # Andromeda Galaxy
    "M42": {"ra": 83.8208, "dec": -5.3897},      # Orion Nebula (J2000 05h35m17s -05d23'23")
    "M43": {"ra": 83.8800, "dec": -5.2844},
    "M13": {"ra": 250.4235, "dec": 36.4613},     # Hercules Cluster
    "M45": {"ra": 56.75, "dec": 24.1167},        # Pleiades
    "M27": {"ra": 299.9017, "dec": 22.7211},     # Dumbbell Nebula
    "M51": {"ra": 202.4696, "dec": 47.1952},     # Whirlpool Galaxy
    "M57": {"ra": 283.3961, "dec": 33.0290},     # Ring Nebula
    "M81": {"ra": 148.8882, "dec": 69.0654},
    "M82": {"ra": 148.9684, "dec": 69.4096},
    "M104": {"ra": 189.9977, "dec": -11.6231},   # Sombrero Galaxy
    "NGC 1976": {"ra": 83.8208, "dec": -5.3897}, # Orion Nebula (SIMBAD ID)
    "NGC 6992": {"ra": 314.72, "dec": 31.74},    # Eastern Veil
    "NGC 7000": {"ra": 305.25, "dec": 44.50},    # North America Nebula
}

ALIASES = {
    "ORION NEBULA": "M42",
    "ANDROMEDA GALAXY": "M31",
    "HERCULES CLUSTER": "M13",
    "PLEIADES": "M45",
    "DUMBBELL NEBULA": "M27",
    "WHIRLPOOL GALAXY": "M51",
    "RING NEBULA": "M57",
    "SOMBRERO GALAXY": "M104",
}

_NETWORK_EXC = tuple(
    t for t in (
        "TimeoutError", "ConnectionError", "OSError", "URLError",
    ) if t in __builtins__ or True
)


class ResolveNetworkError(Exception):
    """SIMBAD unreachable (timeout, DNS, HTTP error, rate limit)."""


class ResolveNotFound(Exception):
    """Catalog reachable but object not found."""


def _load_cache() -> dict:
    try:
        with open(CACHE_PATH, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def _save_cache(cache: dict) -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CACHE_PATH, "w", encoding="utf-8") as fh:
            json.dump(cache, fh, indent=2)
    except Exception:
        pass


def _query_simbad(name: str) -> dict[str, float]:
    """Single SIMBAD query via astroquery. Raises ResolveNetworkError or ResolveNotFound."""
    from astroquery.simbad import Simbad
    from astropy.coordinates import SkyCoord
    try:
        table = Simbad.query_object(name)
    except Exception as exc:
        raise ResolveNetworkError(str(exc)) from exc
    if table is None or len(table) == 0:
        raise ResolveNotFound(name)
    row = table[0]
    ra_col = "RA" if "RA" in table.colnames else "ra"
    dec_col = "DEC" if "DEC" in table.colnames else "dec"
    ra_h = float(row[ra_col])
    dec_d = float(row[dec_col])
    # astroquery <0.4.8 returns sexagesimal strings; >=0.4.8 degrees floats
    if ra_h > 24.0:
        # already degrees
        ra_deg, dec_deg = ra_h, dec_d
    else:
        c = SkyCoord(ra=ra_h, dec=dec_d, unit=("hourangle", "deg"), frame="icrs")
        ra_deg, dec_deg = float(c.ra.deg), float(c.dec.deg)
    return {"ra": ra_deg, "dec": dec_deg}


def resolve_target_coords(target_name: str, *, retries: int = 3,
                          backoff: float = 2.0) -> dict[str, float] | None:
    """
    Resolve a target name to {'ra': dec degrees, 'dec': decimal degrees} (J2000).

    Order: persistent cache -> SIMBAD (with retries on network errors) ->
    curated hard-coded fallback (only when SIMBAD unreachable and object known).

    Raises ResolveNetworkError when SIMBAD is unreachable and neither cache
    nor fallback can serve; raises ResolveNotFound when the catalog answers
    but the object does not exist.
    """
    key = target_name.strip().upper()
    cache = _load_cache()

    # 1. cache
    if key in cache:
        return dict(cache[key])

    # aliases: normalize common names to catalog IDs for cache/fallback lookup
    alias_key = ALIASES.get(key, key)

    # 2. SIMBAD with retry/backoff on network errors
    last_net_error: Exception | None = None
    for attempt in range(retries):
        try:
            coords = _query_simbad(target_name)
            cache[key] = coords
            _save_cache(cache)
            return coords
        except ResolveNotFound:
            raise
        except ResolveNetworkError as exc:
            last_net_error = exc
            if attempt < retries - 1:
                time.sleep(backoff * (2 ** attempt))

    # 3. fallback (SIMBAD unreachable, object in curated list)
    fb = FALLBACK_COORDS.get(alias_key)
    if fb is not None:
        return {"ra": fb["ra"], "dec": fb["dec"], "source": "hardcoded_fallback"}

    raise ResolveNetworkError(
        f"SIMBAD unreachable after {retries} attempts ({last_net_error})"
    ) from last_net_error
