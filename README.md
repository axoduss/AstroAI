# AstroAI

*Applicazione di elaborazione astrophotografica agentica: un agente LLM guidata una pipeline completa di post-processing — calibrazione, allineamento, stacking, rimozione gradiente, denoising, stretch — con revisione umana (Human-in-the-Loop) sulle decisioni critiche.*

> **Nota sul nome:** il progetto si chiama **AstroAI**. Deriva dal progetto *Muphrid* (di Micah Shanks), da cui questo fork origina. Il pacchetto Python e il modulo si chiamano ancora `muphrid` per compatibilità: è una rinomina temporanea, verrà completata in una versione futura. Finché non sarà fatto, i comandi di avvio usano `python -m muphrid`.

AstroAI orchestra strumenti open-source di image processing — **Siril**, **GraXpert**, **StarNet2**, **ASTAP**, Astropy, Photutils, scikit-image — attraverso un agente LangGraph pilotato da un LLM locale (Ollama, ad esempio `gemma4:e4b`) o cloud. L'obiettivo non è un filtro "un click": è un agente di elaborazione data-driven che prova varianti, confronta i risultati, spiega i trade-off e si ferma per l'approvazione umana dove conta il gusto.

![AstroAI — UI Gradio: chat dell'agente, anteprima e log di attività](docs/muphrid_screenshot.png)

## Requisiti

- **Windows 10/11** (piattaforma di test; il codice è multipiattaforma ma testato su Windows)
- **Python 3.12+**
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- **Ollama** con un modello installato (es. `ollama pull gemma4:e4b`) oppure una chiave API cloud (Together AI, Anthropic, OpenAI)

## Installazione

```bash
git clone https://github.com/axoduss/AstroAI.git
cd AstroAI
uv sync
```

Poi crea un file `.env` nella cartella del progetto con i percorsi dei binari esterni e la configurazione LLM (vedi [Configurazione ambiente](#configurazione-ambiente)) e avvia:

```bash
uv run python -m muphrid
```

> Il modulo si chiama ancora `muphrid` anche se il progetto è AstroAI: è temporaneo e sarà rinominato in futuro.

All'avvio l'app controlla i binari esterni e la connessione a Ollama, e riporta chiaramente cosa manca. Per una diagnosi completa in qualsiasi momento:

```bash
uv run python -m muphrid.doctor
```

## Strumenti esterni

| Strumento | Scopo | Obbligatorio |
|-----------|-------|--------------|
| [Siril](https://siril.org) 1.4+ (CLI) | Calibrazione, registration, stacking, background extraction | Sì |
| [GraXpert](https://www.graxpert.com) 3.0.2 | Rimozione gradiente AI e denoising | Sì |
| [StarNet2](https://www.starnetastro.com/download/) | Rimozione e restauro stelle | Sì |
| [ExifTool](https://exiftool.org) | Estrazione metadati RAW | Sì |
| [ASTAP](https://www.hnsky.org/astap.htm) | Plate solving astrometrico **offline** | **No — opzionale** |

- **ASTAP è opzionale e non viene eseguito all'avvio**: il controllo di avvio non lo richiede e la pipeline funziona anche senza. Serve solo quando l'agente ha bisogno del plate solving; scarica inoltre un database di stelle dal [sito di ASTAP](https://www.hnsky.org/astap.htm) (D05, ~470 MB, sufficiente per campi ≥ 0,6°, oppure D80, ~1,25 GB, sempre valido) e mettilo nella stessa cartella di `astap.exe`.
- Il doctor rileva i binari in questo ordine: variabile in `.env`, percorsi di installazione noti per OS, poi `PATH`. Ciascun binario deve esistere **ed** eseguirsi correttamente.
- Su macOS, StarNet2 richiede tipicamente la rimozione della quarantena:

```bash
chmod +x /path/to/starnet2
xattr -d com.apple.quarantine /path/to/starnet2
codesign --force --sign - /path/to/starnet2
```

## Configurazione ambiente

AstroAI supporta un file `.env` nella cartella radice del progetto (o nella directory di lavoro). Le variabili riconosciute dal codice:

| Variabile | Significato |
|-----------|-------------|
| `MUPHIRD_FORCE_CPU=1` | Forza l'esecuzione CPU di tutti gli strumenti AI anche se è rilevata una GPU (escape hatch, utile per driver instabili) |
| `SIRIL_BIN` | Percorso completo di `siril.exe` / `siril-cli` |
| `GRAXPERT_BIN` | Percorso completo dell'eseguibile CLI di GraXpert |
| `STARNET_BIN` | Percorso completo dell'eseguibile StarNet2 |
| `STARNET_WEIGHTS` | Percorso di `StarNet2_weights.pt` |
| `EXIFTOOL_BIN` | Override opzionale del binario ExifTool (altrimenti si usa `PATH`) |
| `ASTAP_BIN` | Percorso di `astap.exe` se non in una posizione standard (serve solo se usi il plate solving) |
| `OLLAMA_HOST` | Host del daemon Ollama (default: `http://127.0.0.1:11434`) |
| `OLLAMA_NUM_CTX` | Finestra di contesto per i modelli Ollama (default: `16384`; il default di Ollama, 2048, è troppo piccolo per l'agente) |
| `LLM_PROVIDER` | `ollama` (default se il daemon risponde), `together`, `anthropic`, `openai` |
| `LLM_MODEL` | Nome del modello; con `LLM_PROVIDER=ollama` qualsiasi modello è accettato |
| `TOGETHER_API_KEY` / `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | Chiavi per i provider cloud |

Esempio su Windows (in `.env`, usa le barre normali anche su Windows):

```env
SIRIL_BIN=C:/Program Files/Siril/bin/siril.exe
GRAXPERT_BIN=C:/Program Files/GraXpert/cli/GraXpert.exe
STARNET_BIN=C:/Tools/starnet2_windows/starnet2.exe
STARNET_WEIGHTS=C:/Tools/starnet2_windows/StarNet2_weights.pt
EXIFTOOL_BIN=C:/Tools/exiftool/exiftool.exe
OLLAMA_HOST=http://127.0.0.1:11434
OLLAMA_NUM_CTX=16384
```

Altri file di configurazione:

| File | Scopo |
|------|-------|
| `processing.toml` | Modello, limiti di ricorsione, budget per fase, profili di elaborazione |
| `hitl_config.toml` | Quali strumenti si fermano per la revisione umana, default della modalità autonoma |
| `equipment.toml` | Valori camera/telescopio assenti dai metadati |

## Rilevamento hardware automatico

All'avvio AstroAI rileva l'hardware e configura gli strumenti di conseguenza. **Non esiste alcuna scelta statica**: il rilevamento avviene a runtime e ogni strumento AI interroga il modulo hardware prima di invocare un binario.

- GPU compatibile rilevata via **CUDA** (PyTorch) o **DirectML** (`torch_directml`) → accelerazione ML.
- Nessuna GPU compatibile → esecuzione CPU.
- Escape hatch: `MUPHIRD_FORCE_CPU=1` fissa il verdetto su CPU a prescindere dall'hardware rilevato.

Dettagli per strumento:

- **GraXpert denoising**: su Windows GraXpert usa ONNX Runtime con DirectML, che fallisce duramente (`0x80004005`) su macchine senza GPU compatibile. Quando nessuna GPU è rilevata, AstroAI passa `-gpu false` alla CLI di GraXpert e forza l'inferenza su CPU (sempre funzionante, solo più lenta).
- **GraXpert background extraction**: gira su CPU dentro GraXpert a prescindere (le versioni attuali della subcommand rifiutano `-gpu`), nessun flag passato.
- **StarNet2**: binario PyTorch, parte sempre — PyTorch ricade su CPU in automatico, solo più lentamente senza GPU.

## Tab Sistema nella GUI

La UI Gradio include una scheda **Sistema** che mostra:

- sistema operativo e tipo di acceleratore rilevato (CUDA/DirectML/nessuno), disponibilità di PyTorch;
- stato di ogni strumento esterno: trovato (e da dove: `.env`, percorso noto, `PATH`) con versione;
- l'**executor effettivo per ogni strumento AI** (GraXpert denoising, GraXpert background extraction, StarNet2), deciso a runtime;
- i file dei pesi StarNet2, se presenti.

Lo stesso rapporto è disponibile da terminale con `uv run python -m muphrid.doctor`.

## Human-in-the-Loop

Le fasi critiche dell'elaborazione — rimozione del gradiente, denoising, stretch e altre scelte soggettive — passano attraverso un **gate di revisione**: l'agente si ferma e presenta una proposta nella UI.

- L'agente può creare **più varianti** della stessa fase, confrontarle e presentarti i candidati.
- Nella UI le varianti (workbench passivo) sono separate dalla proposta attiva su cui si decide.
- Puoi fare domande in chat, chiedere più iterazioni o fornire feedback, oppure **approvare esplicitamente** un candidato per far proseguire la pipeline.
- Configuri quali strumenti si fermano per la revisione in `hitl_config.toml`; la modalità autonoma (`--autonomous` o toggle in UI) salta i gate e lascia all'agente il commit delle varianti.
- **Checkpoint/resume**: lo stato è persistito via LangGraph (SQLite); una sessione interrotta si può riprendere dopo il riavvio con `--resume <session-id>` o dalla UI.

## Pipeline

La pipeline copre l'intero percorso dai raw all'immagine finita:

1. **Ingest** dei raw (FITS e RAW di camera: `.CR2`, `.ARW`, `.RAF`, …) e lettura metadati via ExifTool
2. **Calibrazione**: master dark/flat/bias e calibrazione dei light
3. **Allineamento** (registration) e selezione dei frame
4. **Stacking** e auto-crop
5. **Rimozione gradiente** (GraXpert) e calibrazione colore
6. **Denoising** (GraXpert AI) e deconvoluzione
7. **Stretch** (autostretch/GHS), curve, contrasto, saturazione, gestione stelle (StarNet2)
8. **Export** dell'immagine finale

In ogni fase l'agente analizza quantitativamente lo stato dell'immagine (Astropy, Photutils, wavelets, istogrammi, statistiche sulle stelle, stime SNR) e usa queste misure per guidare le decisioni. Tutto l'output viene scritto in `runs/<session-id>/`: i file raw di input non vengono mai modificati. Il log di audit per ogni run è in `runs/<session-id>/processing_log.md`.

### Layout del dataset

```text
my-dataset/
  lights/    # oppure light/
  darks/     # oppure dark/
  flats/     # oppure flat/
  bias/      # oppure biases/, bias_frames/
```

I file RAW di camera richiedono talvolta pixel size e tipo di sensore in `equipment.toml` se i metadati non li riportano.

## Uso

### GUI Gradio

```bash
uv run python -m muphrid
```

Nella UI: inserisci la cartella del dataset, il nome del target (es. `M42 Orion Nebula`), eventuali contesti (Bortle, SQM, filtro, seeing) e premi **Start Processing**.

### CLI

```bash
uv run muphrid process /percorso/dataset --target "M42 Orion Nebula" --bortle 5
```

Flag utili: `--sqm 20.8`, `--notes "L-eNhance, gain 100"`, `--resume <session-id>` per riprendere una sessione salvata, `--autonomous` per saltare i gate HITL, `--db checkpoints.db` per un database di checkpoint personalizzato.

## Licenza

Distribuito sotto **GNU General Public License v3.0 o successiva** — vedi [LICENSE](LICENSE). Il progetto origina come fork di [Muphrid](https://github.com/Jomonsugi/muphrid) (© Micah Shanks), rilasciato con la stessa licenza.

## Riconoscimenti

Costruito con LangGraph, LangChain, Gradio, Siril, GraXpert, StarNet2, ASTAP, Astropy, Photutils, scikit-image, PyWavelets, Pydantic, Typer, SQLite.

## Troubleshooting

Problemi noti già risolti in questa versione:

- **GraXpert denoising fallisce su PC senza GPU** (ONNX Runtime / DirectML, `0x80004005`): risolto — quando nessuna GPU compatibile è rilevata, il denoising viene eseguito forzatamente su CPU (`-gpu false`). Per forzare CPU in ogni caso: `MUPHIRD_FORCE_CPU=1` in `.env`.
- **Finestra di ASTAP che si apriva all'avvio**: risolto — ASTAP non è più richiesto né eseguito all'avvio; è opzionale e viene invocato solo per il plate solving.
- **Denoising NL-Bayes**: normalizzato al profilo standard.
- **StuckLoopError al resume di una sessione**: risolto.

Per qualsiasi altro problema sugli strumenti esterni, parti dal doctor:

```bash
uv run python -m muphrid.doctor
```
