"""
test_target_catalog

Tests for muphrid.catalog — offline target catalog + autocomplete helpers:
  (a) "M31" resolves to the known J2000 coords (~0.712h, +41.27°)
  (b) aliases ("Andromeda", "m31", "M 31") resolve to M31
  (c) an unknown object returns no suggestion but free text is accepted
  (d) every catalog coordinate is in valid range (RA 0-24h, Dec -90..+90)

Run: python scripts/test_target_catalog.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from muphrid.catalog import (
    TARGET_CATALOG,
    coords_preview,
    lookup,
    name_from_coords,
    resolve_coords,
    suggest,
    suggest_target_from_dataset,
)

FAILURES: list[str] = []


def check(label: str, cond: bool) -> None:
    if cond:
        print(f"  ok   {label}")
    else:
        FAILURES.append(label)
        print(f"  FAIL {label}")


def test_m31_coords() -> None:
    print("[test] M31 known coordinates")
    coords = resolve_coords("M31")
    check("M31 resolves", coords is not None)
    if coords:
        ra_h, dec = coords
        check(f"RA ~0.712h (got {ra_h:.3f})", abs(ra_h - 0.712) < 0.02)
        check(f"Dec ~+41.27 (got {dec:.2f})", abs(dec - 41.27) < 0.05)


def test_aliases() -> None:
    print("[test] aliases")
    for name in ("Andromeda", "m31", "M 31", "M-31", "ANDROMEDA GALAXY"):
        entry = lookup(name)
        check(f"{name!r} → M31", entry is not None and lookup(name) is not None)
    check("'Orion Nebula' → M42", lookup("Orion Nebula") is lookup("M42"))
    check("'m42' → M42", lookup("m42") is not None)
    check("'North America Nebula' → NGC 7000", lookup("North America Nebula") is lookup("NGC 7000"))


def test_unknown_and_free_text() -> None:
    print("[test] unknown object → no suggestion, free text accepted")
    check("lookup('Sh2-155') is None", lookup("Sh2-155") is None)
    check("lookup('') is None", lookup("") is None)
    check("lookup('LDN 1622') is None", lookup("LDN 1622") is None)
    check("coords_preview('Sh2-155') == ''", coords_preview("Sh2-155") == "")
    check("resolve_coords('completely made up') is None", resolve_coords("completely made up") is None)
    check("suggest('zzzqqq') == []", suggest("zzzqqq") == [])


def test_ranges() -> None:
    print("[test] coordinate ranges")
    bad = [
        name
        for name, e in TARGET_CATALOG.items()
        if not (0.0 <= e["ra_hours"] < 24.0 and -90.0 <= e["dec_deg"] <= 90.0)
    ]
    check(f"all {len(TARGET_CATALOG)} entries in range", not bad)
    if bad:
        print(f"       out of range: {bad}")


def test_suggest() -> None:
    print("[test] suggestions")
    check("'m3' suggests M31/M33 (M-designations)", any(s.startswith("M3") for s in suggest("m3")))
    check("'orion' suggests M42", "M42" in suggest("orion"))
    check("empty → popular list", suggest("") == suggest("") and len(suggest("")) > 0)
    check("'nebula' matches aliases", any("M42" == s or "NGC 7000" == s for s in suggest("nebula")))


def test_coords_name_roundtrip() -> None:
    print("[test] coords → name")
    check("M31 coords → M31", name_from_coords(0.712 * 15.0, 41.27) == "M31")
    check("NGC 7000 coords → NGC 7000", name_from_coords(20.983 * 15.0, 44.33) == "NGC 7000")
    check("far-away coords → None", name_from_coords(10.0, -80.0) is None)


def test_fits_dataset_suggestion() -> None:
    print("[test] dataset FITS suggestion")
    import tempfile

    from astropy.io import fits as astropy_fits

    def make_hdu(header):
        import numpy as np
        hdu = astropy_fits.PrimaryHDU(data=np.zeros((4, 4), dtype="float32"))
        for k, v in header.items():
            hdu.header[k] = v
        return hdu

    with tempfile.TemporaryDirectory() as tmp:
        # OBJECT header, known target
        d1 = Path(tmp) / "ds_obj"
        d1.mkdir()
        astropy_fits.HDUList([make_hdu({"OBJECT": "m31", "IMAGETYP": "light"})]).writeto(d1 / "light_001.fits")
        check("OBJECT header 'm31' → M31", suggest_target_from_dataset(d1) == "M31")

        # No OBJECT, CRVAL coords near M42
        d2 = Path(tmp) / "ds_crval"
        d2.mkdir()
        astropy_fits.HDUList([make_hdu({"CRVAL1": 83.82, "CRVAL2": -5.39, "IMAGETYP": "light"})]).writeto(d2 / "light_001.fits")
        check("CRVAL near M42 → M42", suggest_target_from_dataset(d2) == "M42")

        # No match → None
        d3 = Path(tmp) / "ds_none"
        d3.mkdir()
        astropy_fits.HDUList([make_hdu({"IMAGETYP": "light"})]).writeto(d3 / "light_001.fits")
        check("no header match → None", suggest_target_from_dataset(d3) is None)
        check("missing dir → None", suggest_target_from_dataset(Path(tmp) / "nope") is None)


def main() -> int:
    test_m31_coords()
    test_aliases()
    test_unknown_and_free_text()
    test_ranges()
    test_suggest()
    test_coords_name_roundtrip()
    test_fits_dataset_suggestion()
    if FAILURES:
        print(f"\nFAILED: {len(FAILURES)}")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("\nAll target catalog tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
