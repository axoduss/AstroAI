"""
resolve_target

Resolve an astronomical target name to RA/DEC coordinates (J2000, decimal degrees)
via SIMBAD. Returns coordinates that are passed as target_coords / approximate_coords
to any tool that performs plate solving (color_calibrate, plate_solve).

This is a mandatory early step in every pipeline run. The target name is required
input — the pipeline cannot proceed to plate-dependent operations (color_calibrate, plate_solve) without
known coordinates, since blind wide-field plate solving is unreliable without a
position hint, especially for manual lenses without EXIF focal length metadata.

Call this immediately after ingest_dataset. Store ra/dec in agent state and pass to
color_calibrate and plate_solve.

Requires internet access (queries the CDS SIMBAD name resolver).
"""

from __future__ import annotations

import json
from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_core.tools.base import InjectedToolCallId
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from pydantic import BaseModel, Field

from muphrid.catalog import resolve_coords as _catalog_coords
from muphrid.equipment import resolve_target_coords
from muphrid.simbad_resolve import ResolveNetworkError, ResolveNotFound
from muphrid.graph.state import AstroState


class ResolveTargetInput(BaseModel):
    target_name: str | None = Field(
        default=None,
        description=(
            "Target name to resolve. If None, reads from session state. "
            "SIMBAD accepts catalog names ('M42', 'NGC 1976') and common names "
            "('Orion Nebula', 'Andromeda Galaxy'). Do NOT pass free-form strings "
            "like 'M42 Orion Nebula' — use just 'M42' or just 'Orion Nebula'."
        ),
    )


def _try_resolve(name: str):
    """Try SIMBAD with the given name, then with just the first token.

    Returns (coords, resolved_via, error) where error is None, or a dict with
    'kind' ('network'|'not_found') and a user-facing message.

    Resolution order: local catalog (muphrid.catalog, offline, covers every
    dropdown entry) -> SIMBAD (retry/backoff + persistent cache + curated
    fallback for famous objects).
    """
    # 0. local catalog: exact J2000 coords for every dropdown target, no network
    cat = _catalog_coords(name)
    if cat is not None:
        ra_deg = float(cat[0]) * 15.0
        return {"ra": ra_deg, "dec": float(cat[1])}, "catalogo locale", None
    last_error = None
    for candidate in (name, name.split()[0] if name.split() else None):
        if not candidate:
            continue
        try:
            coords = resolve_target_coords(candidate)
        except ResolveNetworkError as exc:
            last_error = {
                "kind": "network",
                "message": (
                    f"SIMBAD unreachable (network error): {exc}. "
                    "Check the internet connection / access to simbad.cds.unistra.fr "
                    "and retry. This is NOT an unknown-target problem."
                ),
            }
            continue
        except ResolveNotFound:
            last_error = {
                "kind": "not_found",
                "message": f"SIMBAD does not know the object '{candidate}'.",
            }
            continue
        if coords is not None:
            return coords, candidate, None
    return None, name, last_error or {
        "kind": "not_found",
        "message": f"SIMBAD could not resolve '{name}'.",
    }


@tool(args_schema=ResolveTargetInput)
def resolve_target(
    target_name: str | None = None,
    tool_call_id: Annotated[str, InjectedToolCallId] = None,
    state: Annotated[AstroState, InjectedState] = None,
) -> Command:
    """
    Resolve the session target name to RA/DEC coordinates via SIMBAD.

    Reads the target name from session state (set at pipeline initialization),
    or accepts an explicit override. Stores the resolved coordinates in
    dataset.acquisition_meta.target_coords for downstream plate solving tools
    (color_calibrate, plate_solve).

    SIMBAD accepts catalog names ('M42', 'NGC 1976', 'IC 434') and common names
    ('Orion Nebula', 'Andromeda Galaxy'). Do NOT pass combined strings like
    'M42 Orion Nebula' — use just 'M42' or just 'Orion Nebula'.

    If resolution fails, the tool automatically retries with just the first word
    of the name before returning a failure result.
    """
    session_name = ((state or {}).get("session") or {}).get("target_name")
    query = (target_name or session_name or "").strip()

    if not query:
        return Command(update={"messages": [_tool_msg(tool_call_id, {
            "status": "failed",
            "error": "Nessun nome target disponibile (né argomento né session.target_name).",
        })]})

    coords, resolved_via, error = _try_resolve(query)
    if coords is None:
        kind = error["kind"]
        if kind == "network":
            err_text = (
                f"Rete non raggiungibile durante la risoluzione di '{query}'. "
                "Verifica la connessione internet e l'accesso a SIMBAD "
                "(simbad.cds.unistra.fr), poi riprova. Non e' un problema di nome target."
            )
        else:
            err_text = (
                f"SIMBAD non riconosce '{query}' (il catalogo risponde, l'oggetto non esiste "
                "con questo nome). Prova un nome piu' breve ('M42', 'NGC 1976') o un nome "
                "comune ('Orion Nebula'), evitando stringhe combinate come 'M42 Orion Nebula'."
            )
        return Command(update={"messages": [_tool_msg(tool_call_id, {
            "status": "failed",
            "target_name": query,
            "error_kind": kind,
            "error": err_text,
        })]})

    summary = {
        "status": "resolved",
        "queried_as": query,
        "resolved_via": resolved_via,
        "ra": coords["ra"],
        "dec": coords["dec"],
    }
    if coords.get("source") == "hardcoded_fallback":
        summary["warning"] = (
            "SIMBAD irraggiungibile: usate coordinate hard-coded di fallback per un "
            "oggetto celebre (J2000). Verificare prima dell'uso in lavorazioni critiche."
        )
    if resolved_via != query:
        summary["warning"] = (
            f"Risolto solo tramite il primo token '{resolved_via}': "
            "verifica che l'oggetto sia quello giusto."
        )
    return Command(update={
        "dataset": {"acquisition_meta": {
            "target_coords": {"ra": coords["ra"], "dec": coords["dec"]},
        }},
        "messages": [_tool_msg(tool_call_id, summary)],
    })


def _tool_msg(tool_call_id: str, payload: dict) -> ToolMessage:
    return ToolMessage(
        content=json.dumps(payload, indent=2, default=str),
        tool_call_id=tool_call_id,
        name="resolve_target",
    )