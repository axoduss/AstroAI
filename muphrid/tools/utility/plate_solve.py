"""
plate_solve

Determine precise celestial coordinates and pixel scale via astrometric plate
solving. Standalone tool, independent of color_calibrate (which shares
build_platesolve_cmd with it).

Two backends:
  * Siril `platesolve` (default): online catalogs or local Astrometry.net.
  * ASTAP (use_astap=True): local, offline solver, see muphrid/tools/_astap.py.
    It runs on a temporary copy of the current image, so the user's file is
    never modified.

Siril commands (verified against Siril 1.4 CLI docs):
    platesolve [-force] [image_center_coords] [-focal=] [-pixelsize=]
               [-noflip] [-downscale] [-order=] [-radius=] [-disto=]
               [-limitmag=[+-]] [-catalog=] [-nocrop]
               [-localasnet [-blindpos] [-blindres]]
"""

from __future__ import annotations

import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_core.tools.base import InjectedToolCallId
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from pydantic import BaseModel, Field

from muphrid.tools._guards import current_image_or_error, require_state_key_or_error
from muphrid.equipment import equipment_from_state
from muphrid.graph.state import AstroState
from muphrid.tools._siril import SirilError, run_siril_script, siril_script_path
from muphrid.tools._astap import (
    AstapError,
    find_astap_bin,
    fov_from_scale,
    solve_with_astap,
)
from muphrid.tools.linear.color_calibrate import _read_wcs_from_fits


# ── Pydantic input schema ──────────────────────────────────────────────────────

class PlateSolveInput(BaseModel):
    force_resolve: bool = Field(
        default=False,
        description="Force a new solve even if WCS already present in the FITS header.",
    )
    no_flip: bool = Field(
        default=False,
        description=(
            "Do not auto-flip the image if detected as upside-down. "
            "Use when you know the orientation is correct."
        ),
    )
    downscale: bool = Field(
        default=False,
        description=(
            "Downsample the image for faster star detection. "
            "Use for large images (> 6000px wide) where solving is slow."
        ),
    )
    sip_order: int | None = Field(
        default=None,
        description=(
            "SIP distortion polynomial order (1–5). Higher orders model more "
            "distortion but need more stars. Default from Siril preferences."
        ),
    )
    search_radius: float | None = Field(
        default=None,
        description=(
            "Cone search radius in degrees for near-search when initial solve fails. "
            "0 disables near search. Default from Siril preferences. For the ASTAP "
            "fallback this becomes the -r square search radius (degrees)."
        ),
    )
    save_disto: str | None = Field(
        default=None,
        description="Save the plate solve solution as a distortion file at this path.",
    )
    limitmag: str | None = Field(
        default=None,
        description=(
            "Override automatic star magnitude limit. "
            "'+2': deeper (more stars). '-2': shallower (brighter only). "
            "'12': absolute magnitude limit."
        ),
    )
    catalog: str | None = Field(
        default=None,
        description=(
            "Force a specific star catalog: 'tycho2', 'nomad', 'localgaia', "
            "'gaia', 'ppmxl', 'brightstars', 'apass'. "
            "Default: auto-selected based on FOV and magnitude. Ignored by the "
            "ASTAP fallback (offline database, no catalog choice)."
        ),
    )
    no_crop: bool = Field(
        default=False,
        description=(
            "Disable center crop for wide-field images (FOV > 5°). "
            "Without this, Siril crops to center for star detection."
        ),
    )
    use_local_astrometry_net: bool = Field(
        default=False,
        description=(
            "Use local Astrometry.net solve-field for solving. More powerful "
            "for unknown fields but requires local index files installed."
        ),
    )
    blind_pos: bool = Field(
        default=False,
        description=(
            "Solve blindly for position (with -localasnet). "
            "Use when image location is completely unknown."
        ),
    )
    blind_res: bool = Field(
        default=False,
        description=(
            "Solve blindly for resolution (with -localasnet). "
            "Use when image sampling/scale is completely unknown."
        ),
    )
    findstar: dict | None = Field(
        default=None,
        description=(
            "setfindstar options to apply before platesolve. Accepts the same fields "
            "as siril_register's findstar parameter: sigma, relax, radius, roundness, convergence, "
            "profile, focal, pixelsize, reset. "
            "Example: {'sigma': 0.5, 'relax': True}. "
            "Use when platesolve reports 'not enough stars detected'. Ignored by the ASTAP fallback."
        ),
    )
    use_astap: bool = Field(
        default=False,
        description=(
            "Solve locally with ASTAP instead of Siril's platesolve. Requires astap.exe "
            "installed (set ASTAP_BIN in .env if not in a standard location) plus one "
            "star database (D05/D20/D50/D80). 100% offline: no catalogs downloaded. "
            "PREFERRED when Siril's online catalogs fail repeatedly."
        ),
    )


# ── Command builder (Siril path — unchanged from upstream) ────────────────────

def build_platesolve_cmd(
    focal_length_mm: float | None = None,
    pixel_size_um: float | None = None,
    approximate_coords: dict | None = None,
    force_resolve: bool = False,
    no_flip: bool = False,
    downscale: bool = False,
    sip_order: int | None = None,
    search_radius: float | None = None,
    save_disto: str | None = None,
    limitmag: str | None = None,
    catalog: str | None = None,
    no_crop: bool = False,
    use_local_astrometry_net: bool = False,
    blind_pos: bool = False,
    blind_res: bool = False,
) -> str:
    """Build the Siril platesolve command string with all available options."""
    parts = ["platesolve"]

    # Siril's parser checks for coordinates FIRST (word[1] not starting with '-'
    # or negative number), then processes flags. -force must come AFTER coords.
    # Source: src/core/command.c — coords parsed before the flags while-loop.
    # The official docs show -force first, but that contradicts the source.
    if approximate_coords:
        ra = approximate_coords.get("ra")
        dec = approximate_coords.get("dec")
        if ra is not None and dec is not None:
            parts.append(f"{ra} {dec}")

    if force_resolve:
        parts.append("-force")

    if focal_length_mm is not None and focal_length_mm > 0:
        parts.append(f"-focal={focal_length_mm}")
    if pixel_size_um is not None and pixel_size_um > 0:
        parts.append(f"-pixelsize={pixel_size_um}")
    if no_flip:
        parts.append("-noflip")
    if downscale:
        parts.append("-downscale")
    if sip_order is not None:
        parts.append(f"-order={sip_order}")
    if search_radius is not None:
        parts.append(f"-radius={search_radius}")
    if save_disto is not None:
        # save_disto is expected to be pre-sanitized by the caller via
        # siril_script_path() so it contains no whitespace. Builder stays
        # pure (no working_dir dependency).
        parts.append(f"-disto={save_disto}")
    if limitmag is not None:
        parts.append(f"-limitmag={limitmag}")
    if catalog is not None:
        parts.append(f"-catalog={catalog}")
    if no_crop:
        parts.append("-nocrop")
    if use_local_astrometry_net:
        parts.append("-localasnet")
        if blind_pos:
            parts.append("-blindpos")
        if blind_res:
            parts.append("-blindres")

    return " ".join(parts)


def _parse_field_of_view(stdout: str) -> dict | None:
    m_w = re.search(r"field.*?width[^\d]*([\d.]+)\s*['\"]", stdout, re.IGNORECASE)
    m_h = re.search(r"field.*?height[^\d]*([\d.]+)\s*['\"]", stdout, re.IGNORECASE)
    if m_w and m_h:
        return {
            "width_arcmin": float(m_w.group(1)),
            "height_arcmin": float(m_h.group(1)),
        }
    return None


def _parse_rotation(stdout: str) -> float | None:
    m = re.search(r"rotation[^\d\-]*([\-\d.]+)\s*deg", stdout, re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


# ── ASTAP fallback (new) ──────────────────────────────────────────────────────

def _failure_message(summary: dict, tool_call_id: str | None) -> Command:
    return Command(update={
        "metadata": {
            "plate_solve_coords": None,
            "pixel_scale": None,
        },
        "messages": [ToolMessage(
            content=json.dumps(summary, indent=2, default=str),
            tool_call_id=tool_call_id,
        )],
    })


def _solve_with_astap_fallback(
    working_dir: Path,
    img_path: Path,
    focal_length_mm: float,
    pixel_size_um: float,
    resolved_coords: dict | None,
    search_radius: float | None,
    downscale: bool,
    tool_call_id: str | None,
) -> Command:
    """Run the ASTAP solve on a temp copy of the current image and return the
    standard plate_solve Command. The user's image file is never modified:
    ASTAP with -update writes the WCS into the temp copy's header, and we
    read it back with the canonical _read_wcs_from_fits reader."""
    astap_bin = find_astap_bin()
    if not astap_bin:
        return _failure_message({
            "status": "failed",
            "error": "ASTAP not found",
            "hint": (
                "Install ASTAP (native Windows solver): program from "
                "https://www.hnsky.org/astap.htm (installer at "
                "https://www.hnsky.org/astap_setup.exe) plus ONE star database "
                "(D05 if FOV ≥ 0.6°, ~470 MB; D80 ~1.25 GB, always usable). "
                "Default install path C:\\Program Files\\astap\\astap.exe; set "
                "ASTAP_BIN=C:/Program Files/astap/astap.exe in .env if elsewhere."
            ),
        }, tool_call_id)

    temp_fits = Path(working_dir) / f"_platesolve_astap_{uuid.uuid4().hex[:8]}.fit"
    shutil.copyfile(img_path, temp_fits)

    fov_deg = fov_from_scale(
        height_px=int(temp_fits_data_shape(temp_fits)[0]),
        pixel_size_um=pixel_size_um,
        focal_length_mm=focal_length_mm,
    )
    ra_hours = dec_deg = None
    if resolved_coords:
        ra_deg = resolved_coords.get("ra")
        dec_deg_val = resolved_coords.get("dec")
        if ra_deg is not None and 0.0 <= float(ra_deg) <= 360.0:
            ra_hours = float(ra_deg) / 15.0
        if dec_deg_val is not None and -90.0 <= float(dec_deg_val) <= 90.0:
            dec_deg = float(dec_deg_val)

    try:
        try:
            solve_with_astap(
                image_path=temp_fits,
                astap_bin=astap_bin,
                search_radius_deg=search_radius if search_radius and search_radius > 0 else 5.0,
                downsample=2 if downscale else 0,
                fov_deg=fov_deg,
                ra_hours=ra_hours,
                dec_deg=dec_deg,
                timeout=180,
            )
        except AstapError as exc:
            hint = ""
            if exc.exit_code == 1:
                hint = ("Widen search_radius (e.g. 15) or drop the coords hint; "
                        "try downscale=True.")
            elif exc.exit_code == 2:
                hint = "Image has too few stars for solving — not a config problem."
            elif exc.exit_code in (32, 33):
                hint = ("ASTAP is installed but its star database is missing or "
                        "unreadable — (re)install one (D05/D20/D50/D80) from "
                        "https://www.hnsky.org/astap.htm")
            return _failure_message({
                "status": "failed",
                "solver": "astap",
                "error": f"ASTAP plate solving failed: {exc}",
                "hint": hint,
            }, tool_call_id)

        if not temp_fits.exists():
            return _failure_message({
                "status": "failed",
                "solver": "astap",
                "error": "ASTAP reported success but the temp FITS copy is missing",
            }, tool_call_id)

        wcs_info = _read_wcs_from_fits(temp_fits, pixel_size_um=pixel_size_um)
        if wcs_info.get("ra") is None or wcs_info.get("dec") is None:
            return _failure_message({
                "status": "failed",
                "solver": "astap",
                "error": "ASTAP exited 0 but no WCS could be read from the FITS header",
                "wcs_read_error": wcs_info.get("wcs_read_error"),
            }, tool_call_id)

        measured_fl = wcs_info.get("measured_focal_length_mm")
        coords = {"ra": wcs_info.get("ra"), "dec": wcs_info.get("dec")}
        pixel_scale = wcs_info.get("pixel_scale_arcsec")

        summary = {
            "status": "solved",
            "solver": "astap",
            "ra": coords.get("ra"),
            "dec": coords.get("dec"),
            "pixel_scale_arcsec": pixel_scale,
            "measured_focal_length_mm": measured_fl,
            "input_focal_length_mm": focal_length_mm,
            "input_pixel_size_um": pixel_size_um,
            "resolved_coords_hint": resolved_coords,
            "wcs_source": wcs_info.get("wcs_source"),
        }

        dataset_delta: dict = {}
        if measured_fl and measured_fl > 0:
            dataset_delta["acquisition_meta"] = {"focal_length_mm": float(measured_fl)}
            if focal_length_mm and abs(measured_fl - focal_length_mm) > 1.0:
                summary["state_update"] = (
                    f"Updated acquisition_meta.focal_length_mm: "
                    f"{focal_length_mm:.1f} → {measured_fl:.1f} (measured by ASTAP)."
                )
            else:
                summary["state_update"] = (
                    f"Wrote acquisition_meta.focal_length_mm = {measured_fl:.1f} "
                    f"(measured by ASTAP)."
                )

        update: dict = {
            "metadata": {
                "plate_solve_coords": coords,
                "pixel_scale": pixel_scale,
            },
            "messages": [ToolMessage(
                content=json.dumps(summary, indent=2, default=str),
                tool_call_id=tool_call_id,
            )],
        }
        if dataset_delta:
            update["dataset"] = dataset_delta
        return Command(update=update)
    finally:
        # ASTAP also drops .ini / .wcs sidecar files next to the input image.
        for leftover in (
            temp_fits,
            temp_fits.with_suffix(".ini"),
            temp_fits.with_suffix(".wcs"),
        ):
            try:
                leftover.unlink(missing_ok=True)
            except OSError:
                pass


def temp_fits_data_shape(fits_path: Path) -> tuple[int, int]:
    """Return (height, width) of the FITS primary image, (0, 0) on failure."""
    try:
        from astropy.io import fits as astropy_fits
        with astropy_fits.open(str(fits_path)) as hdul:
            hdr = hdul[0].header
            return int(hdr.get("NAXIS2", 0)), int(hdr.get("NAXIS1", 0))
    except Exception:
        return 0, 0


# ── LangChain tool ────────────────────────────────────────────────────────────

@tool(args_schema=PlateSolveInput)
def plate_solve(
    force_resolve: bool = False,
    no_flip: bool = False,
    downscale: bool = False,
    sip_order: int | None = None,
    search_radius: float | None = None,
    save_disto: str | None = None,
    limitmag: str | None = None,
    catalog: str | None = None,
    no_crop: bool = False,
    use_local_astrometry_net: bool = False,
    blind_pos: bool = False,
    blind_res: bool = False,
    findstar: dict | None = None,
    use_astap: bool = False,
    tool_call_id: Annotated[str, InjectedToolCallId] = None,
    state: Annotated[AstroState, InjectedState] = None,
) -> Command:
    """
    Astrometric plate solving — determines celestial coordinates and pixel
    scale (arcsec/pixel) of the image.

    Two solver backends:
      * Siril platesolve (default): solving runs inside Siril, which consults
        online catalogs (Gaia, NOMAD…) or a local Astrometry.net (-localasnet).
      * ASTAP (use_astap=True): fully local/native solver, no network, no
        catalog configuration — RECOMMENDED on machines where Siril's catalogs
        keep failing. Needs astap.exe + one star database (D05/D20/D50/D80).

    State contract:
      paths.current_image — REQUIRED, the image to solve. It is only set
        after siril_stack produces the integrated master light: on a fresh
        dataset (ingest phase) this tool returns a structured error telling
        you to run the preprocessing pipeline first. It takes no path
        argument — it reads the current image from state.
      Required (refused when null):
        acquisition_meta.focal_length_mm
        acquisition_meta.pixel_size_um
      Optional:
        acquisition_meta.target_coords — position hint (very useful for both
        backends; for ASTAP it becomes -ra/-spd).

    On success the measured focal length is written back to
    acquisition_meta.focal_length_mm (both backends).

    Troubleshooting failed solves:
      - If Siril fails repeatedly with catalog/network errors, retry with
        use_astap=True (offline, robust).
      - First ensure acquisition_meta.target_coords is populated (run
        resolve_target). A rough RA/DEC hint helps enormously.
      - Try downscale=True for large images (> 6000px).
      - Try a different catalog (gaia, nomad, tycho2) with the Siril backend.
      - Increase limitmag ('+2' or '+3') for sparse fields (Siril backend).
      - Widen search_radius (e.g. 15–30) if the coords hint may be off.
      - ASTAP exit code meanings come back in the failure message (1 = no
        solution, 2 = too few stars, 32/33 = star database problem).
    """
    # Defensive state reads: on a fresh run (pre-stack) current_image is
    # None and Path(None) raises an opaque os.fspath TypeError, which the
    # stuck-loop detector counts as a failure and the LLM retries blindly.
    # Return a structured, actionable tool error instead.
    working_dir, wdir_err = require_state_key_or_error(
        state, tool_call_id, ("dataset", "working_dir"),
        prerequisite="ingest_dataset",
        what="plate_solve (it needs the dataset working directory)",
    )
    if wdir_err is not None:
        return wdir_err

    image_path = (state.get("paths") or {}).get("current_image")
    if not image_path or not str(image_path).strip():
        return _failure_message({
            "status": "failed",
            "error": "plate_solve needs an image to solve, but paths.current_image "
                     "is not set in state (it is None on a fresh dataset).",
            "what_to_do": (
                "Plate solving runs on the integrated master light. Follow the "
                "pipeline first: ingest_dataset → build_masters (bias, dark, flat) "
                "→ calibrate_lights → siril_register → siril_stack. Then call "
                "plate_solve again — do NOT retry it before stacking: without a "
                "stacked image it will keep failing with this same error."
            ),
            "current_phase_hint": (
                "Also make sure resolve_target has populated "
                "acquisition_meta.target_coords before solving."
            ),
        }, tool_call_id)

    img_path = Path(str(image_path))
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # State-canonical equipment reads. Refuses cleanly when null.
    acq = equipment_from_state(
        state, require=("focal_length_mm", "pixel_size_um"),
    )
    focal_length_mm = float(acq["focal_length_mm"])
    resolved_px_um = float(acq["pixel_size_um"])
    resolved_coords = acq.get("target_coords")

    # ── ASTAP fallback path ────────────────────────────────────────────────
    if use_astap:
        return _solve_with_astap_fallback(
            working_dir=Path(working_dir),
            img_path=img_path,
            focal_length_mm=focal_length_mm,
            pixel_size_um=resolved_px_um,
            resolved_coords=resolved_coords,
            search_radius=search_radius,
            downscale=downscale,
            tool_call_id=tool_call_id,
        )

    # ── Original Siril path (unchanged) ────────────────────────────────────
    # Rewrite save_disto to a whitespace-free reference before building the
    # command. Siril's tokenizer splits arguments on whitespace and would
    # truncate any unsanitized path that lives under a dataset root with
    # spaces.
    safe_save_disto = (
        siril_script_path(save_disto, working_dir) if save_disto else None
    )

    cmd = build_platesolve_cmd(
        focal_length_mm=focal_length_mm,
        pixel_size_um=resolved_px_um,
        approximate_coords=resolved_coords,
        force_resolve=force_resolve,
        no_flip=no_flip,
        downscale=downscale,
        sip_order=sip_order,
        search_radius=search_radius,
        save_disto=safe_save_disto,
        limitmag=limitmag,
        catalog=catalog,
        no_crop=no_crop,
        use_local_astrometry_net=use_local_astrometry_net,
        blind_pos=blind_pos,
        blind_res=blind_res,
    )

    # plate_solve produces NO durable output by default — Siril solves
    # in memory and discards the WCS when the script exits. We need to
    # force a save so we can read the WCS keywords (CRVAL1/CRVAL2/CD…)
    # straight out of the FITS header via astropy. Using a unique stem
    # under the working dir keeps the original image untouched.
    temp_stem = f"_platesolve_{uuid.uuid4().hex[:8]}"
    temp_fits = Path(working_dir) / f"{temp_stem}.fit"

    script: list[str] = [f"load {img_path.stem}"]
    if findstar is not None:
        from muphrid.tools.preprocess.register import (
            SetFindStarOptions,
            _build_setfindstar_cmd,
        )
        fs_cmd = _build_setfindstar_cmd(SetFindStarOptions(**findstar))
        if fs_cmd:
            script.append(fs_cmd)
    script.append(cmd)
    script.append(f"save {temp_stem}")

    try:
        result = run_siril_script(script, working_dir=working_dir, timeout=120)

        # The .fit suffix is Siril's default; .fits is also possible if
        # FITS_EXTENSION is configured otherwise. Probe both.
        if not temp_fits.exists():
            alt = Path(working_dir) / f"{temp_stem}.fits"
            if alt.exists():
                temp_fits = alt

        # Read the canonical WCS keywords Siril wrote to the FITS header.
        wcs_info = _read_wcs_from_fits(temp_fits, pixel_size_um=resolved_px_um)
        fov = _parse_field_of_view(result.stdout)
        rotation = _parse_rotation(result.stdout)

        if wcs_info.get("ra") is None or wcs_info.get("dec") is None:
            failure_summary = {
                "status": "failed",
                "error": "plate solving completed but WCS could not be read from FITS header",
                "wcs_read_error": wcs_info.get("wcs_read_error"),
                "pltsolvd": wcs_info.get("pltsolvd"),
                "input_focal_length_mm": focal_length_mm,
                "input_pixel_size_um": resolved_px_um,
                "resolved_coords_hint": resolved_coords,
                "siril_stdout_tail": (result.stdout or "")[-500:],
                "hint": (
                    "If this recurs (Siril online catalogs unavailable/missing), "
                    "retry with use_astap=True for a fully local solve."
                ),
            }
            return _failure_message(failure_summary, tool_call_id)

        measured_fl = wcs_info.get("measured_focal_length_mm")
        coords = {"ra": wcs_info.get("ra"), "dec": wcs_info.get("dec")}
        pixel_scale = wcs_info.get("pixel_scale_arcsec")

        summary = {
            "status": "solved",
            "solver": "siril",
            "ra": coords.get("ra"),
            "dec": coords.get("dec"),
            "pixel_scale_arcsec": pixel_scale,
            "measured_focal_length_mm": measured_fl,
            "field_of_view": fov,
            "rotation_deg": rotation,
            "input_focal_length_mm": focal_length_mm,
            "input_pixel_size_um": resolved_px_um,
            "resolved_coords_hint": resolved_coords,
            "wcs_source": wcs_info.get("wcs_source"),
        }

        dataset_delta: dict = {}
        if measured_fl and measured_fl > 0:
            dataset_delta["acquisition_meta"] = {"focal_length_mm": float(measured_fl)}
            if focal_length_mm and abs(measured_fl - focal_length_mm) > 1.0:
                summary["state_update"] = (
                    f"Updated acquisition_meta.focal_length_mm: "
                    f"{focal_length_mm:.1f} → {measured_fl:.1f} "
                    f"(measured from plate solution; subsequent scale-sensitive "
                    f"tools will use {measured_fl:.1f})."
                )
            else:
                summary["state_update"] = (
                    f"Wrote acquisition_meta.focal_length_mm = {measured_fl:.1f} "
                    f"(measured from plate solution)."
                )

        update: dict = {
            "metadata": {
                "plate_solve_coords": coords,
                "pixel_scale": pixel_scale,
            },
            "messages": [ToolMessage(content=json.dumps(summary, indent=2, default=str), tool_call_id=tool_call_id)],
        }
        if dataset_delta:
            update["dataset"] = dataset_delta
        return Command(update=update)

    except SirilError as exc:
        stdout_lower = exc.result.stdout.lower() + exc.result.stderr.lower()
        if any(kw in stdout_lower for kw in ("plate", "wcs", "astrometry", "solve", "match")):
            failure_summary = {
                "status": "failed",
                "error": "plate solving failed — WCS not found",
                "input_focal_length_mm": focal_length_mm,
                "input_pixel_size_um": resolved_px_um,
                "resolved_coords_hint": resolved_coords,
                "siril_stdout_tail": exc.result.stdout[-500:] if exc.result.stdout else None,
                "hint": (
                    "If this recurs (Siril online catalogs unavailable/missing), "
                    "retry with use_astap=True for a fully local solve."
                ),
            }
            return _failure_message(failure_summary, tool_call_id)
        raise
    finally:
        try:
            if temp_fits.exists():
                temp_fits.unlink()
        except OSError:
            pass
