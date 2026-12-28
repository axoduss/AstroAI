"""
Environment loading, external dependency verification, and processing profiles.

Call check_dependencies() once at startup before any tool is invoked.
The LLM is NOT instantiated here — that happens in graph/planner.py (Phase 7).
This module only validates that the right API key and binaries are present.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from muphrid.hardware import get_hardware_info

# Load .env from the project root (folder containing processing.toml) and,
# as a fallback, from the current working directory. Loading only from the
# CWD silently ignores the .env when the app is launched from elsewhere
# (e.g. a Windows shortcut with a different "Start in" folder), which makes
# LLM_PROVIDER fall back to the model default and can demand API keys that
# were in fact configured.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
load_dotenv()


# ── Errors ─────────────────────────────────────────────────────────────────────

class ConfigError(RuntimeError):
    """Raised when a required environment variable is missing or invalid."""


# ── Ollama settings ───────────────────────────────────────────────────────────

_OLLAMA_HOST_DEFAULT = "http://127.0.0.1:11434"
_OLLAMA_NUM_CTX_DEFAULT = 16384


def get_ollama_host() -> str:
    """Ollama server host, from OLLAMA_HOST env (default: local daemon)."""
    return _optional("OLLAMA_HOST", _OLLAMA_HOST_DEFAULT) or _OLLAMA_HOST_DEFAULT


def get_ollama_num_ctx() -> int:
    """Context window for Ollama models (OLLAMA_NUM_CTX env, default 16384).

    The Ollama default of 2048 is far too small for this agent: system prompt
    plus phase analysis easily exceed it and the model silently truncates.
    """
    raw = _optional("OLLAMA_NUM_CTX", "")
    try:
        return int(raw) if raw else _OLLAMA_NUM_CTX_DEFAULT
    except ValueError:
        return _OLLAMA_NUM_CTX_DEFAULT


class OllamaUnavailable(RuntimeError):
    """Raised when the Ollama daemon is not reachable at OLLAMA_HOST."""


def list_ollama_models() -> list[dict]:
    """Query the Ollama daemon for the models currently installed.

    Returns a list of dicts: {"name", "size", "size_gb", "modified"}, sorted by
    name. Raises OllamaUnavailable when the daemon does not respond — callers
    decide whether that is fatal (CLI startup check) or not (Gradio dropdown).
    """
    import json
    import urllib.error
    import urllib.request

    host = get_ollama_host().rstrip("/")
    url = f"{host}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError) as exc:
        raise OllamaUnavailable(
            f"Ollama non in esecuzione su {host} — avvialo (ollama serve) "
            f"o controlla OLLAMA_HOST in .env. ({exc.__class__.__name__})"
        ) from exc

    models: list[dict] = []
    for m in data.get("models", []):
        name = m.get("name", "")
        size = int(m.get("size", 0))
        models.append({
            "name": name,
            "size": size,
            "size_gb": round(size / 1e9, 1),
            "modified": (m.get("modified_at", "") or "")[:10],
        })
    models.sort(key=lambda x: x["name"])
    return models


class DependencyError(RuntimeError):
    """Raised when a required external binary or library is missing or outdated."""


# ── processing.toml loader ────────────────────────────────────────────────────

_PROCESSING_CFG: dict = {}


def _load_processing_config() -> dict:
    """Load processing.toml if it exists. Called once at module load."""
    global _PROCESSING_CFG
    if _PROCESSING_CFG:
        return _PROCESSING_CFG
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib # type: ignore[no-reuse-def]

    cfg_path = Path(__file__).resolve().parent.parent / "processing.toml"
    if cfg_path.exists():
        with open(cfg_path, "rb") as f:
            _PROCESSING_CFG = tomllib.load(f)
    return _PROCESSING_CFG


_load_processing_config()


def _pcfg(section: str, key: str, default=None):
    """Read a value from processing.toml with dotted section path."""
    parts = section.split(".")
    d = _PROCESSING_CFG
    for p in parts:
        d = d.get(p, {})
    return d.get(key, default)


# ── Environment helpers ────────────────────────────────────────────────────────

def _require(key: str) -> str:
    """Require from env (secrets + machine paths only)."""
    value = os.environ.get(key, "").strip()
    if not value:
        raise ConfigError(
            f"Required environment variable '{key}' is not set. "
            f"Set it in .env or your shell environment (~/.zshrc)."
        )
    return value


def _optional(key: str, default: str = "") -> str:
    """Read from env, falling back to default."""
    return os.environ.get(key, default).strip()


# ── Settings ───────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Settings:
    # LLM
    llm_provider: str # "together" | "anthropic" | "openai"
    llm_model: str
    llm_temperature: float | None # None = use model default
    llm_thinking: bool # enable thinking/extended thinking mode
    llm_thinking_budget: int # token budget for Anthropic extended thinking
    together_api_key: str # required when llm_provider == "together"
    anthropic_api_key: str # required when llm_provider == "anthropic"

    # External binaries
    siril_bin: str
    graxpert_bin: str
    starnet_bin: str # absolute path to the starnet2 executable
    starnet_weights: str # absolute path to StarNet2_weights.pt

    # LangSmith (optional tracing)
    langchain_tracing: bool
    langchain_api_key: str
    langchain_project: str


# ── Per-model defaults ─────────────────────────────────────────────────────────
# Each model has correct temperature and thinking mode settings baked in.
# Users can override via .env but these are the researched defaults.

_MODEL_DEFAULTS: dict[str, dict] = {
    # Kimi K2.6: thinking mode enabled by default, fixed temp 1.0
    # Instant mode: temp 0.6. Any other temp value errors.
    "moonshotai/Kimi-K2.6": {
        "provider": "together",
        "temperature": None, # don't send — model uses fixed 1.0 (thinking) or 0.6 (instant)
        "thinking": True,
        "thinking_budget": 0, # not applicable for Kimi
    },
    # Claude Sonnet: extended thinking requires temp 1.0
    "claude-sonnet-4-6": {
        "provider": "anthropic",
        "temperature": 1.0, # required for extended thinking
        "thinking": True,
        "thinking_budget": 10000,
    },
    # DeepSeek V3.1: no thinking mode, temp 0 for deterministic tool calling
    "deepseek-ai/DeepSeek-V3.1": {
        "provider": "together",
        "temperature": 0.0,
        "thinking": False,
        "thinking_budget": 0,
    },
    # ── Local models via Ollama (provider "ollama") ────────────────────────────
    # Tool calling is only reliable on models ≥ 14B: smaller models frequently
    # emit malformed tool calls and the agent stalls. qwen2.5:14b is the safest
    # local choice for the full agentic pipeline; qwen2.5-VL additionally has
    # vision, so the same chat model can analyze image previews.
    # Temperature 0.0 → deterministic tool calling (same rationale as DeepSeek).
    "qwen2.5:14b": {
        "provider": "ollama",
        "temperature": 0.0,
        "thinking": False,
        "thinking_budget": 0,
    },
    "qwen2.5:32b": {
        "provider": "ollama",
        "temperature": 0.0,
        "thinking": False,
        "thinking_budget": 0,
    },
    "llama3.1:8b": {
        "provider": "ollama",
        "temperature": 0.0,
        "thinking": False,
        "thinking_budget": 0,
    },
    # Vision-capable hybrid: handles tool calling AND the base64 image previews
    # the agent sends via model.invoke() for visual analysis.
    "qwen2.5vl:7b": {
        "provider": "ollama",
        "temperature": 0.0,
        "thinking": False,
        "thinking_budget": 0,
    },
    # ── OpenAI (provider "openai") ─────────────────────────────────────────────
    # Reasoning models: in Chat Completions temperature must NOT be sent when
    # function tools are bound; make_llm() handles this via
    # _is_openai_reasoning_model() and always sends reasoning_effort
    # (default 'none', configurable via OPENAI_REASONING_EFFORT).
    "gpt-5.2": {
        "provider": "openai",
        "temperature": None, # never sent on reasoning models
        "thinking": False,
        "thinking_budget": 0,
    },
    "gpt-5-mini": {
        "provider": "openai",
        "temperature": None,
        "thinking": False,
        "thinking_budget": 0,
    },
    # ── GPT-6 family (catalog: gpt-6-astra, gpt-6.1-sol, gpt-6-sol,
    # gpt-6.1-terra, gpt-6-luna — all reasoning models). gpt-6.2-sol is NOT
    # in the public catalog; kept for retrocompatibility with existing configs.
    "gpt-6-astra": {
        "provider": "openai",
        "temperature": None,
        "thinking": False,
        "thinking_budget": 0,
    },
    "gpt-6.1-sol": {
        "provider": "openai",
        "temperature": None,
        "thinking": False,
        "thinking_budget": 0,
    },
    "gpt-6-sol": {
        "provider": "openai",
        "temperature": None,
        "thinking": False,
        "thinking_budget": 0,
    },
    "gpt-6.1-terra": {
        "provider": "openai",
        "temperature": None,
        "thinking": False,
        "thinking_budget": 0,
    },
    "gpt-6-luna": {
        "provider": "openai",
        "temperature": None,
        "thinking": False,
        "thinking_budget": 0,
    },
    "gpt-6.2-sol": {
        "provider": "openai",
        "temperature": None,
        "thinking": False,
        "thinking_budget": 0,
    },
    # Non-reasoning models: standard sampling parameters.
    "gpt-4o": {
        "provider": "openai",
        "temperature": 0.0,
        "thinking": False,
        "thinking_budget": 0,
    },
    "gpt-4o-mini": {
        "provider": "openai",
        "temperature": 0.0,
        "thinking": False,
        "thinking_budget": 0,
    },
}

def _get_model_defaults(model: str, provider: str = "") -> dict:
    """Return the settings for a given model.

    Cloud models (together/anthropic/openai) must be listed in _MODEL_DEFAULTS.
    For Ollama the list is NOT rigid: if the provider is "ollama" and the
    model has no explicit entry, sensible local defaults are returned
    (temperature None → the model's own default, thinking off). An explicit
    _MODEL_DEFAULTS entry for an Ollama model still wins, so per-model
    overrides (e.g. a pinned temperature) remain possible.
    """
    if model in _MODEL_DEFAULTS:
        return _MODEL_DEFAULTS[model]
    if model:
        for key, defaults in _MODEL_DEFAULTS.items():
            if provider and defaults["provider"] != provider:
                continue   # la corrispondenza parziale vale solo per lo stesso provider
            if key in model or model in key:
                return defaults
    if provider == "ollama":
        return {"provider": "ollama", "temperature": None, "thinking": False, "thinking_budget": 0}
    raise ConfigError(
        f"Model '{model}' is not configured in _MODEL_DEFAULTS for provider "
        f"'{provider}'. Cloud models (together/anthropic/openai) must be listed "
        f"in _MODEL_DEFAULTS; Ollama models are accepted dynamically. "
        f"Known models: {', '.join(_MODEL_DEFAULTS.keys())}"
    )


def load_settings() -> Settings:
    # Priority: os.environ (if set) > processing.toml > hardcoded default.
    # Env vars intentionally override TOML for CI and one-off runtime control.

    # Model: LLM_MODEL is OPTIONAL — a default/preference only. If unset and
    # Ollama answers, pick the first installed model as the starting default
    # (the real choice happens in the Gradio dropdown).
    model = _optional("LLM_MODEL", "")

    # Provider: explicit env var wins. With LLM_PROVIDER=ollama ANY model name
    # is accepted (dynamic, no rigid list); otherwise the model must be known.
    provider_override = _optional("LLM_PROVIDER", "")
    ollama_only = False
    if not model and not provider_override:
        # No model and no provider configured: assume Ollama if the daemon
        # answers; otherwise fall back to the configured cloud default.
        try:
            installed = list_ollama_models()
            provider = "ollama"
            ollama_only = True
            model_defaults = {"provider": "ollama", "temperature": None, "thinking": False, "thinking_budget": 0}
            if installed:
                model = installed[0]["name"]  # first available model as default
        except OllamaUnavailable:
            model = _pcfg("model", "default", "moonshotai/Kimi-K2.6")
            model_defaults = _get_model_defaults(model)
            provider = model_defaults["provider"]
    elif provider_override:
        provider = provider_override.lower()
        model_defaults = _get_model_defaults(model, provider)
    else:
        model_defaults = _get_model_defaults(model)
        provider = model_defaults["provider"]

    if provider == "together":
        together_key = _require("TOGETHER_API_KEY")
        anthropic_key = _optional("ANTHROPIC_API_KEY")
    elif provider == "anthropic":
        together_key = _optional("TOGETHER_API_KEY")
        anthropic_key = _require("ANTHROPIC_API_KEY")
    elif provider == "openai":
        together_key = _optional("TOGETHER_API_KEY")
        anthropic_key = _optional("ANTHROPIC_API_KEY")
        _require("OPENAI_API_KEY")
    elif provider == "ollama":
        # Local models need no API key. OLLAMA_HOST reachability is checked
        # later in check_dependencies() — not here, so a bad host doesn't
        # prevent the app from booting.
        together_key = _optional("TOGETHER_API_KEY")
        anthropic_key = _optional("ANTHROPIC_API_KEY")
    else:
        raise ConfigError(
            f"LLM_PROVIDER '{provider}' (from model '{model}') is not valid. "
            "Choose: together | anthropic | openai | ollama"
        )

    # Per-model defaults for temperature and thinking mode
    temp_str = _optional("LLM_TEMPERATURE", "")
    temperature = float(temp_str) if temp_str else model_defaults["temperature"]
    thinking_str = _optional("LLM_THINKING", "")
    thinking = thinking_str.lower() == "true" if thinking_str else model_defaults["thinking"]
    thinking_budget = int(_optional("LLM_THINKING_BUDGET", str(model_defaults["thinking_budget"])))

    # Tracing
    tracing_env = _optional("LANGCHAIN_TRACING_V2", "")
    tracing = tracing_env.lower() == "true" if tracing_env else _pcfg("tracing", "enabled", False)

    # LangSmith reads LANGCHAIN_PROJECT directly from os.environ to route
    # traces. If the user hasn't set it explicitly (in shell or .env), export
    # the value from processing.toml so traces land in the configured project
    # instead of the SDK's "default" fallback. Existing env var wins as the
    # override.
    if tracing and not _optional("LANGCHAIN_PROJECT"):
        project = _pcfg("tracing", "project", "muphrid")
        if project:
            os.environ["LANGCHAIN_PROJECT"] = project

    return Settings(
        llm_provider=provider,
        llm_model=model,
        llm_temperature=temperature,
        llm_thinking=thinking,
        llm_thinking_budget=thinking_budget,
        together_api_key=together_key,
        anthropic_api_key=anthropic_key,
        siril_bin=_optional("SIRIL_BIN", "siril-cli"),
        graxpert_bin=_optional("GRAXPERT_BIN", "graxpert"),
        starnet_bin=_require("STARNET_BIN"),
        starnet_weights=_require("STARNET_WEIGHTS"),
        langchain_tracing=tracing,
        langchain_api_key=_optional("LANGCHAIN_API_KEY"),
        langchain_project=_optional("LANGCHAIN_PROJECT", "") or _pcfg("tracing", "project", "muphrid"),
    )


# ── Dependency verification ────────────────────────────────────────────────────

def _check_siril(siril_bin: str) -> None:
    if not shutil.which(siril_bin):
        raise DependencyError(
            f"siril-cli not found at '{siril_bin}'. "
            "Install Siril ≥ 1.4 and ensure 'siril-cli' is on your PATH, "
            "or set SIRIL_BIN in .env to the full binary path. "
            "Download: https://siril.org/download/"
        )
    result = subprocess.run(
        [siril_bin, "--version"], capture_output=True, text=True, timeout=10
    )
    output = (result.stdout + result.stderr).strip()
    match = re.search(r"(\d+)\.(\d+)", output)
    if not match:
        raise DependencyError(
            f"Could not parse Siril version from: {output!r}"
        )
    major, minor = int(match.group(1)), int(match.group(2))
    if (major, minor) < (1, 4):
        raise DependencyError(
            f"Siril {major}.{minor} is too old. Muphrid requires Siril ≥ 1.4. "
            "Upgrade: https://siril.org/download/"
        )


def configure_siril_for_equipment(sensor_type_override: str | None = None) -> str:
    """
    Write Siril demosaic preferences derived from equipment.toml.

    Siril has no per-command flag for Markesteijn pass count — it is a global
    preference in ~/.config/siril/siril.cfg. This function sets it correctly
    for the declared sensor type so the agent never needs to reason about it:

      xtrans → xtrans_passes=3 (Markesteijn 3-pass, best quality)
      bayer → xtrans_passes=1 (Markesteijn not used for Bayer; reset to default)
      mono → xtrans_passes=1 (no CFA demosaic needed)

    `sensor_type_override` lets the Gradio app force a sensor type at boot
    time (the user's UI selection); when None, equipment.toml is canonical.

    Returns the sensor_type string for logging.
    Raises ConfigError if equipment.toml is missing or sensor_type is unrecognised.
    """
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib # type: ignore[no-reuse-def]

    equipment_path = Path(__file__).resolve().parent.parent / "equipment.toml"
    if not equipment_path.exists():
        raise ConfigError(
            f"equipment.toml not found at {equipment_path}. "
            "Create it from the project root template."
        )

    with open(equipment_path, "rb") as f:
        equipment = tomllib.load(f)

    sensor_type = (sensor_type_override or "").lower()
    if not sensor_type:
        sensor_type = equipment.get("camera", {}).get("sensor_type", "").lower()
    # sensor_type may be empty when equipment.toml is minimal (e.g. ZWO FITS
    # where sensor_type is detected from file headers, not equipment.toml).
    # Default to 1 xtrans pass (correct for Bayer and mono).
    if sensor_type and sensor_type not in ("xtrans", "bayer", "mono"):
        raise ConfigError(
            f"equipment.toml camera.sensor_type={sensor_type!r} is not recognised. "
            "Valid values: 'xtrans' | 'bayer' | 'mono'."
        )

    xtrans_passes = 3 if sensor_type == "xtrans" else 1

    cfg_dir = Path.home() / ".config" / "siril"
    cfg_file = cfg_dir / "siril.cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    # Parse existing config preserving all other settings, update xtrans_passes
    lines: list[str] = cfg_file.read_text().splitlines() if cfg_file.exists() else []
    in_core = False
    found_core = False
    found_key = False
    out: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped == "[core]":
            in_core = True
            found_core = True
            out.append(line)
        elif stripped.startswith("[") and in_core:
            if not found_key:
                out.append(f"xtrans_passes={xtrans_passes}")
                found_key = True
            in_core = False
            out.append(line)
        elif in_core and stripped.startswith("xtrans_passes"):
            out.append(f"xtrans_passes={xtrans_passes}")
            found_key = True
        else:
            out.append(line)

    if not found_core:
        out.append("[core]")
    if not found_key:
        out.append(f"xtrans_passes={xtrans_passes}")

    cfg_file.write_text("\n".join(out) + "\n")
    return sensor_type


def _check_graxpert(graxpert_bin: str) -> None:
    if not shutil.which(graxpert_bin) and not Path(graxpert_bin).exists():
        raise DependencyError(
            f"GraXpert binary not found at '{graxpert_bin}'. "
            "Install GraXpert ≥ 3.0 and ensure the binary is on your PATH, "
            "or set GRAXPERT_BIN in .env. "
            "Download: https://github.com/Steffenhir/GraXpert/releases"
        )



def _check_starnet(starnet_bin: str, starnet_weights: str) -> None:
    """
    StarNet v2 on macOS is a standalone CLI binary downloaded from starnetastro.com.
    We call it directly via subprocess (not through Siril) using STARNET_BIN.
    The MPS-accelerated PyTorch build (starnet2) is preferred for Apple Silicon.

    See .env.example for full installation and code-signing instructions.
    """
    path = Path(starnet_bin)
    if not path.exists():
        raise DependencyError(
            f"StarNet binary not found at '{starnet_bin}'. "
            "Set STARNET_BIN in .env to the absolute path of your starnet2 executable.\n"
            "Installation:\n"
            " 1. Download StarNet v2 (MPS build) from: https://www.starnetastro.com/download/\n"
            " 2. chmod +x starnet2\n"
            " 3. xattr -d com.apple.quarantine starnet2\n"
            " 4. Allow in System Settings > Privacy & Security\n"
            " 5. codesign --force --sign - /path/to/starnet2\n"
            " 6. Set STARNET_BIN and STARNET_WEIGHTS in .env"
        )
    if not os.access(path, os.X_OK):
        raise DependencyError(
            f"StarNet binary at '{starnet_bin}' is not executable. "
            f"Run: chmod +x {starnet_bin}"
        )
    weights_path = Path(starnet_weights)
    if not weights_path.exists():
        raise DependencyError(
            f"StarNet weights file not found at '{starnet_weights}'. "
            "The weights file (StarNet2_weights.pt) ships in the same folder as the binary. "
            "Set STARNET_WEIGHTS in .env to its absolute path."
        )


def _check_exiftool() -> None:
    """ExifTool is installed system-wide (brew install exiftool) and must be on PATH."""
    exiftool_path = shutil.which("exiftool")
    if not exiftool_path:
        raise DependencyError(
            "ExifTool not found on PATH. "
            "Install with: brew install exiftool\n"
            "ExifTool is required for reading EXIF metadata from camera RAW files."
        )
    result = subprocess.run(
        [exiftool_path, "-ver"], capture_output=True, text=True, timeout=10
    )
    version_str = result.stdout.strip()
    try:
        major = int(version_str.split(".")[0])
        if major < 12:
            raise DependencyError(
                f"ExifTool {version_str} is too old. Muphrid requires ExifTool ≥ 12. "
                "Upgrade: brew upgrade exiftool"
            )
    except (ValueError, IndexError):
        raise DependencyError(
            f"Could not parse ExifTool version from: {version_str!r}"
        )


def _check_python_libs() -> None:
    import packaging.version

    issues: list[str] = []

    try:
        import skimage
        if packaging.version.Version(skimage.__version__) < packaging.version.Version("0.22"):
            issues.append(f"scikit-image ≥ 0.22 required (installed: {skimage.__version__})")
    except ImportError:
        issues.append("scikit-image not installed →  uv add scikit-image")

    try:
        import pywt
        if packaging.version.Version(pywt.__version__) < packaging.version.Version("1.6"):
            issues.append(f"PyWavelets ≥ 1.6 required (installed: {pywt.__version__})")
    except ImportError:
        issues.append("PyWavelets not installed →  uv add PyWavelets")

    if issues:
        raise DependencyError(
            "Python library issues:\n " + "\n ".join(issues)
        )


def _check_ollama(settings: Settings) -> None:
    """Verify the Ollama daemon is reachable and the configured model exists.

    Only called when the selected provider is ollama — a missing Ollama must
    not block startup for cloud providers.
    """
    host = get_ollama_host()
    installed = {m["name"] for m in list_ollama_models()}
    model = settings.llm_model
    base = model.split(":")[0]
    if model not in installed and not any(m.split(":")[0] == base for m in installed):
        raise DependencyError(
            f"Il modello '{model}' non è presente in Ollama su {host}. "
            f"Scaricalo con: ollama pull {model}. "
            f"Modelli installati: {', '.join(sorted(installed)) or '(nessuno)'}"
        )


def check_dependencies(settings: Settings | None = None) -> None:
    """
    Verify all external dependencies before the agent starts.
    Raises DependencyError with actionable install instructions on any failure.
    Called once from cli.py before invoking the graph.
    """
    if settings is None:
        settings = load_settings()

    _check_siril(settings.siril_bin)
    _check_graxpert(settings.graxpert_bin)
    _check_starnet(settings.starnet_bin, settings.starnet_weights)
    _check_exiftool()
    _check_python_libs()
    configure_siril_for_equipment()
    # Hardware detection: decide NOW (once, at startup) which executor every
    # AI tool will use. The result is cached in muphrid.hardware and consulted
    # at call time by noise_reduction (GraXpert -gpu), gradient (BGE) and
    # star_removal (StarNet2) — never configured statically.
    hw = get_hardware_info()
    from muphrid.hardware import hardware_summary
    gpu_line, exec_line = hardware_summary()
    print(f"[Muphrid] Hardware: {gpu_line}")
    print(f"[Muphrid] Hardware: {exec_line}")
    if hw.gpu_available:
        print(f"[Muphrid] Hardware: GPU compatible detected ({hw.gpu_kind}) — "
              "AI tools will use GPU acceleration where supported.")
    else:
        print("[Muphrid] Hardware: no compatible GPU detected — AI tools will "
              "run on CPU (GraXpert denoising forced to -gpu false to avoid "
              "the DirectML/ONNX failure; StarNet2 uses PyTorch's CPU fallback).")
    # Ollama check only when the selected provider is local — never blocks
    # cloud providers.
    if settings.llm_provider == "ollama":
        _check_ollama(settings)


# ── OpenAI reasoning models ────────────────────────────────────────────────────
# Models that in Chat Completions reject temperature together with function
# tools and a default reasoning_effort (HTTP 400). Heuristic on the documented
# reasoning families: o1/o3/o4-series, the whole gpt-5 family (including
# gpt-5.x variants and -mini/-nano) and the whole gpt-6 family (gpt-6-astra,
# gpt-6.1-sol, gpt-6-sol, gpt-6.1-terra, gpt-6-luna, and gpt-6.2* if/when it
# ships). Non-reasoning models (gpt-4o, gpt-4o-mini,
# gpt-5-chat-latest...) are unaffected.
_OPENAI_REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5", "gpt-6")
_OPENAI_REASONING_EXCLUDES = ("gpt-5-chat", "gpt-6-chat")


def _is_openai_reasoning_model(model: str) -> bool:
    m = model.strip().lower()
    if any(m.startswith(p) for p in _OPENAI_REASONING_PREFIXES):
        return not any(m.startswith(x) or x in m for x in _OPENAI_REASONING_EXCLUDES)
    # also cover prefixed forms like "openai/gpt-5" or "org/o3-mini"
    return any(part.startswith(p) for part in m.split("/") for p in _OPENAI_REASONING_PREFIXES)


def make_llm(settings: Settings | None = None):
    """
    Return a LangChain chat model bound to the configured provider.

    Together AI uses the OpenAI-compatible API (langchain-openai with
    base_url override). Switching to Anthropic or OpenAI is a one-line
    env change: set LLM_PROVIDER and the corresponding API key.
    """
    if settings is None:
        settings = load_settings()

    if settings.llm_provider == "together":
        from langchain_openai import ChatOpenAI
        kwargs: dict = {
            "model": settings.llm_model,
            "api_key": settings.together_api_key, # type: ignore[arg-type]
            "base_url": "https://api.together.xyz/v1/",
            "timeout": 120,
        }
        # Only send temperature if not None (Kimi K2.6 uses fixed values)
        if settings.llm_temperature is not None:
            kwargs["temperature"] = settings.llm_temperature
        # Kimi K2.6 thinking mode control
        if not settings.llm_thinking and "Kimi" in settings.llm_model:
            kwargs["model_kwargs"] = {
                "extra_body": {"chat_template_kwargs": {"thinking": False}},
            }
        return ChatOpenAI(**kwargs)

    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic # optional dep
        model_kwargs: dict = {
            "extra_headers": {"anthropic-beta": "prompt-caching-2024-07-31"},
        }
        anthro_kwargs: dict = {
            "model": settings.llm_model,
            "api_key": settings.anthropic_api_key, # type: ignore[arg-type]
            "timeout": 120,
            "model_kwargs": model_kwargs,
        }
        if settings.llm_thinking:
            # Extended thinking: temp must be 1.0, set budget
            anthro_kwargs["temperature"] = 1.0
            anthro_kwargs["max_tokens"] = 16000
            anthro_kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": settings.llm_thinking_budget,
            }
        else:
            anthro_kwargs["temperature"] = settings.llm_temperature if settings.llm_temperature is not None else 0.0
        return ChatAnthropic(**anthro_kwargs)

    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI
        oai_kwargs: dict = {
            "model": settings.llm_model,
            "timeout": 120,
        }
        if _is_openai_reasoning_model(settings.llm_model):
            # OpenAI reasoning models (gpt-5*, o-series) reject temperature in
            # Chat Completions when function tools are bound (HTTP 400).
            # Never send temperature; reasoning_effort is configurable via the
            # OPENAI_REASONING_EFFORT env var ('none' = reasoning disabled,
            # which is the safest default for tool-calling agents).
            effort = os.environ.get("OPENAI_REASONING_EFFORT", "").strip().lower()
            if effort not in {"none", "minimal", "low", "medium", "high", "xhigh"}:
                effort = "none"
            oai_kwargs["model_kwargs"] = {"reasoning_effort": effort}
        else:
            # Non-reasoning models: unchanged behavior.
            if settings.llm_temperature is not None:
                oai_kwargs["temperature"] = settings.llm_temperature
        return ChatOpenAI(**oai_kwargs)

    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama # optional dep
        ollama_kwargs: dict = {
            "model": settings.llm_model,
            "base_url": get_ollama_host(),
            # Ollama's default num_ctx (2048) truncates the agent's context;
            # raise it (configurable via OLLAMA_NUM_CTX).
            "num_ctx": get_ollama_num_ctx(),
            "timeout": 300, # local inference can be slow on large models
        }
        # Same temperature policy as the other providers: only send when set.
        if settings.llm_temperature is not None:
            ollama_kwargs["temperature"] = settings.llm_temperature
        return ChatOllama(**ollama_kwargs)

    raise ConfigError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r}")


# ── Processing profiles ────────────────────────────────────────────────────────

PROFILE_DEFAULTS: dict[str, dict] = {
    "conservative": {
        "noise_reduction_modulation": 0.7,
        "stretch_method": "autostretch",
        "stretch_shadows_clip": -2.5,
        "saturation_amount": 0.2,
        "star_weight": 1.0,
        "deconvolution": False,
    },
    "balanced": {
        "noise_reduction_modulation": 0.85,
        "stretch_method": "ghs",
        "stretch_amount": 2.5,
        "saturation_amount": 0.4,
        "star_weight": 0.85,
        "deconvolution": True,
        "deconvolution_iterations": 10,
    },
    "aggressive": {
        "noise_reduction_modulation": 1.0,
        "stretch_method": "ghs",
        "stretch_amount": 4.0,
        "saturation_amount": 0.7,
        "star_weight": 0.6,
        "deconvolution": True,
        "deconvolution_iterations": 20,
    },
}
