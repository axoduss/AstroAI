# AstroAI

*Agentic astrophotography processing application: an LLM agent drives a complete post-processing pipeline — calibration, alignment, stacking, gradient removal, denoising, stretching — with Human-in-the-Loop review on critical decisions.*

> **Note on the name:** the project is called **AstroAI**. It derives from the *Muphrid* project (by Micah Shanks), from which this fork originates. The Python package and module are still named `muphrid` for compatibility: this is a temporary rename that will be completed in a future version. Until then, startup commands use `python -m muphrid`.

AstroAI orchestrates open-source image-processing tools — **Siril**, **GraXpert**, **StarNet2**, **ASTAP**, Astropy, Photutils, scikit-image — through a LangGraph agent driven by a local LLM (Ollama, e.g. `gemma4:e4b`) or a cloud one. The goal is not a "one-click filter": it is a data-driven processing agent that tries variants, compares results, explains the trade-offs and stops for human approval where taste matters.

![AstroAI — Gradio UI: agent chat, preview and activity log](docs/astroid_screenshot.png)

## Requirements

- **Windows 10/11** (test platform; the code is cross-platform but tested on Windows)
- **Python 3.12+**
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- **Ollama** with a model installed (e.g. `ollama pull gemma4:e4b`) or a cloud API key (Together AI, Anthropic, OpenAI)

## Installation

```bash
git clone https://github.com/axoduss/AstroAI.git
cd AstroAI
uv sync
```

Then create a `.env` file in the project folder with the external binary paths and the LLM configuration (see [Environment configuration](#environment-configuration)) and start:

```bash
uv run python -m muphrid
```

> The module is still called `muphrid` even though the project is AstroAI: it is temporary and will be renamed in the future.

On startup the app checks the external binaries and the Ollama connection, and clearly reports what is missing. For a full diagnosis at any time:

```bash
uv run python -m muphrid.doctor
```

## External tools

| Tool | Purpose | Required |
|-----------|-------|--------------|
| [Siril](https://siril.org) 1.4+ (CLI) | Calibration, registration, stacking, background extraction | Yes |
| [GraXpert](https://www.graxpert.com) 3.0.2 | AI gradient removal and denoising | Yes |
| [StarNet2](https://www.starnetastro.com/download/) | Star removal and restoration | Yes |
| [ExifTool](https://exiftool.org) | RAW metadata extraction | Yes |
| [ASTAP](https://www.hnsky.org/astap.htm) | Offline astrometric plate solving | **No — optional** |

- **ASTAP is optional and is not run at startup**: the startup check does not require it and the pipeline works without it. It is only needed when the agent requires plate solving; also download a star database from the [ASTAP website](https://www.hnsky.org/astap.htm) (D05, ~470 MB, sufficient for fields ≥ 0.6°, or D80, ~1.25 GB, always valid) and put it in the same folder as `astap.exe`.
- The doctor detects binaries in this order: variable in `.env`, known per-OS install paths, then `PATH`. Each binary must exist **and** run correctly.
- On macOS, StarNet2 typically requires removing the quarantine flag:

```bash
chmod +x /path/to/starnet2
xattr -d com.apple.quarantine /path/to/starnet2
codesign --force --sign - /path/to/starnet2
```

## Environment configuration

AstroAI supports a `.env` file in the project root (or in the working directory). The variables recognized by the code:

| Variable | Meaning |
|-----------|-------------|
| `MUPHIRD_FORCE_CPU=1` | Force CPU execution of all AI tools even if a GPU is detected (escape hatch, useful with unstable drivers) |
| `SIRIL_BIN` | Full path to `siril.exe` / `siril-cli` |
| `GRAXPERT_BIN` | Full path to the GraXpert CLI executable |
| `STARNET_BIN` | Full path to the StarNet2 executable |
| `STARNET_WEIGHTS` | Path to `StarNet2_weights.pt` |
| `EXIFTOOL_BIN` | Optional ExifTool binary override (otherwise `PATH` is used) |
| `ASTAP_BIN` | Path to `astap.exe` if not in a standard location (only needed if you use plate solving) |
| `OLLAMA_HOST` | Ollama daemon host (default: `http://127.0.0.1:11434`) |
| `OLLAMA_NUM_CTX` | Context window for Ollama models (default: `16384`; Ollama's default, 2048, is too small for the agent) |
| `LLM_PROVIDER` | `ollama` (default if the daemon responds), `together`, `anthropic`, `openai` |
| `LLM_MODEL` | Model name; with `LLM_PROVIDER=ollama` any model is accepted |
| `TOGETHER_API_KEY` / `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | Keys for the cloud providers |

> **Do not configure the LLM model in the `.env`.** On startup the app queries the Ollama `/api/tags` endpoint and proposes the installed models in a dropdown, with a refresh button to re-scan. `LLM_MODEL` is only an optional preference for the initial selection.

Windows example (in `.env`, use regular forward slashes even on Windows):

```env
SIRIL_BIN=C:/Program Files/Siril/bin/siril.exe
GRAXPERT_BIN=C:/Program Files/GraXpert/cli/GraXpert.exe
STARNET_BIN=C:/Tools/starnet2_windows/starnet2.exe
STARNET_WEIGHTS=C:/Tools/starnet2_windows/StarNet2_weights.pt
EXIFTOOL_BIN=C:/Tools/exiftool/exiftool.exe
OLLAMA_HOST=http://127.0.0.1:11434
OLLAMA_NUM_CTX=16384
```

Other configuration files:

| File | Purpose |
|------|-------|
| `processing.toml` | Model, recursion limits, per-stage budget, processing profiles |
| `hitl_config.toml` | Which tools stop for human review, autonomous-mode defaults |
| `equipment.toml` | Camera/telescope values missing from metadata |

## Automatic hardware detection

On startup AstroAI detects the hardware and configures the tools accordingly. **There is no static choice**: detection happens at runtime and every AI tool queries the hardware module before invoking a binary.

- Compatible GPU detected via **CUDA** (PyTorch) or **DirectML** (`torch_directml`) → ML acceleration.
- No compatible GPU → CPU execution.
- Escape hatch: `MUPHIRD_FORCE_CPU=1` pins the verdict to CPU regardless of the detected hardware.

Per-tool details:

- **GraXpert denoising**: on Windows GraXpert uses ONNX Runtime with DirectML, which fails hard (`0x80004005`) on machines without a compatible GPU. When no GPU is detected, AstroAI passes `-gpu false` to the GraXpert CLI and forces CPU inference (always working, just slower).
- **GraXpert background extraction**: runs on CPU inside GraXpert regardless (current versions of the subcommand reject `-gpu`), no flag passed.
- **StarNet2**: PyTorch binary, always runs — PyTorch falls back to CPU automatically, just slower without a GPU.

## System tab in the GUI

The Gradio UI includes a **System** tab that shows:

- operating system and detected accelerator type (CUDA/DirectML/none), PyTorch availability;
- status of each external tool: found (and where from: `.env`, known path, `PATH`) with version;
- the **actual executor for each AI tool** (GraXpert denoising, GraXpert background extraction, StarNet2), decided at runtime;
- the StarNet2 weights files, if present.

The same report is available from the terminal with `uv run python -m muphrid.doctor`.

## Human-in-the-Loop

The critical processing stages — gradient removal, denoising, stretching and other subjective choices — go through a **review gate**: the agent stops and presents a proposal in the UI.

- The agent can create **multiple variants** of the same stage, compare them and present you the candidates.
- In the UI the variants (passive workbench) are separated from the active proposal you decide on.
- You can ask questions in chat, request more iterations or provide feedback, or **explicitly approve** a candidate to let the pipeline continue.
- You configure which tools stop for review in `hitl_config.toml`; autonomous mode (`--autonomous` or the UI toggle) skips the gates and lets the agent commit the variants.
- **Checkpoint/resume**: state is persisted via LangGraph (SQLite); an interrupted session can be resumed after a restart with `--resume <session-id>` or from the UI.

## Pipeline

The pipeline covers the entire path from raws to the finished image:

1. **Ingest** of raws (FITS and camera RAW: `.CR2`, `.ARW`, `.RAF`, …) and metadata reading via ExifTool
2. **Calibration**: master dark/flat/bias and calibration of the lights
3. **Alignment** (registration) and frame selection
4. **Stacking** and auto-crop
5. **Gradient removal** (GraXpert) and color calibration
6. **Denoising** (GraXpert AI) and deconvolution
7. **Stretching** (autostretch/GHS), curves, contrast, saturation, star management (StarNet2)
8. **Export** of the final image

At every stage the agent quantitatively analyzes the state of the image (Astropy, Photutils, wavelets, histograms, star statistics, SNR estimates) and uses these measurements to guide decisions. All output is written to `runs/<session-id>/`: input raw files are never modified. The audit log for each run is in `runs/<session-id>/processing_log.md`.

### Dataset layout

```text
my-dataset/
  lights/    # or light/
  darks/     # or dark/
  flats/     # or flat/
  bias/      # or biases/, bias_frames/
```

Camera RAW files sometimes require pixel size and sensor type in `equipment.toml` if the metadata does not carry them.

## Usage

### Gradio GUI

```bash
uv run python -m muphrid
```

In the UI: enter the dataset folder, the target name (e.g. `M42 Orion Nebula`), optional context (Bortle, SQM, filter, seeing) and press **Start Processing**.

### CLI

```bash
uv run muphrid process /path/to/dataset --target "M42 Orion Nebula" --bortle 5
```

Useful flags: `--sqm 20.8`, `--notes "L-eNhance, gain 100"`, `--resume <session-id>` to resume a saved session, `--autonomous` to skip the HITL gates, `--db checkpoints.db` for a custom checkpoint database.

## License

Distributed under the **GNU General Public License v3.0 or later** — see [LICENSE](LICENSE). The project originates as a fork of [Muphrid](https://github.com/Jomonsugi/muphrid) (© Micah Shanks), released under the same license.

## Acknowledgements

Built with LangGraph, LangChain, Gradio, Siril, GraXpert, StarNet2, ASTAP, Astropy, Photutils, scikit-image, PyWavelets, Pydantic, Typer, SQLite.

## Troubleshooting

### "tool message has no name or call ID" (status 500) with Ollama models

Some Ollama models with strict chat templates (e.g. Muse Glimmer) reject tool-calling requests with:

```
ollama._types.ResponseError: <model>: tool message has no name or call ID (status code: 500)
```

Cause: not an AstroAI bug — a known defect in langchain-ollama (verified on 1.0.1 and 1.2.0): tool results are converted without `tool_name`, and the Ollama client silently drops `tool_call_id`, so the message reaches the server without identity. Upstream: issue [langchain-ai/langchain#41085](https://github.com/langchain-ai/langchain/issues/41085), fix pending in [PR #41596](https://github.com/langchain-ai/langchain/pull/41596).

Workaround: patch the installed package. In `.venv/Lib/site-packages/langchain_ollama/chat_models.py`, function `_convert_messages_to_ollama_messages`, ToolMessage branch, add:

```python
if message.name:
    msg_["tool_name"] = message.name
```

Reapply after every langchain-ollama update until PR #41596 ships in a release.
