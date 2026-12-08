# LLM Switchboard

A Windows desktop app for running local LLM servers on one GPU. It finds the models on your
drive, builds each server's command line from settings you pick in a form, and starts and
stops the servers for you.

![The main window: model library on the left, the selected model and its quick settings on the right](docs/screenshots/main.png)

It drives three engines:

| Engine | What the app does |
|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-server.exe`) | Serves one GGUF model, or runs the router so every model in the library is available on one port and loads on request. |
| [NInfer for Windows](https://github.com/natpate/ninfer-windows) (`ninfer-serve.exe`) | Serves one `.ninfer` artifact, with settings saved per artifact. |
| [Strata](https://github.com/Niko1221/Strata) / [Basalt](https://github.com/jesdga95/basalt) | Launches Strata's server (`strata-*.json`) or Basalt (`bin\basalt.exe serve` for Basalt v2 configs) from each config's own folder. |

You only need the engines you use. llama.cpp alone is enough. The app does not include or
download any engine; get each one from its own project, linked above and under
[Credits](#credits).

## What it gives you

- **Model library.** Point it at a folder laid out like Hugging Face downloads
  (`<root>\<owner>\<repo>\*.gguf`). Follows NTFS directory junctions and symlinks (with cycle
  detection), groups sharded GGUFs cleanly, and detects vision projectors, MTP heads, and draft
  models sitting beside a model.
- **Every flag explained, build-aware.** Each llama-server flag has a control with a hover
  tooltip that says what it does, what it costs, and what happens if you leave it alone. Optional
  flags the selected build does not support (such as `--sleep-park`) are automatically left out
  of the command line and `models.ini`.
- **Global defaults with per-model overrides.** Change a default once and every model follows,
  except where a model deliberately differs.
- **Router mode.** Writes the `models.ini` preset file for llama.cpp's router and reloads a
  running router when settings change. API keys are passed via the `LLAMA_API_KEY` environment
  variable instead of appearing in process command lines.
- **Readable console & process monitor.** A toggle on the Console tab condenses `llama.cpp`,
  `NInfer`, `Strata`, and `Basalt` logs into one line per load, request, sleep/wake, or warning
  (stripping ANSI escapes while keeping the full raw log). The Processes tab lists and stops
  running `llama-server`, `ninfer-serve`, `Strata`, and `Basalt` instances across the machine.
- **Live command preview**, with warnings for a port in use (checking both IPv4 and IPv6
  loopback), flags the selected build does not have, a context above the model's trained size,
  or a model larger than free VRAM.
- **Control API** on `127.0.0.1:8090`, so scripts and agents can start, stop, suspend, and
  resume engines to free the GPU and restore it afterwards. See [CONTROL_API.md](CONTROL_API.md).

## Screenshots

**Every flag has a tooltip** saying what it does, what it costs and what the default is.

![The Flags tab with the tooltip for --cache-type-k](docs/screenshots/flags-tooltip.png)

**The command is built as you change settings**, and can be copied as it is.

![The command preview for a single model](docs/screenshots/command-preview.png)

**Router mode** serves the whole library on one port from a generated preset file.

![Router mode, showing the router command and where its preset file is written](docs/screenshots/router.png)

The screenshots use placeholder model files and a made-up GPU readout.

## Requirements

- Windows 10 or 11. The app uses `taskkill`, PowerShell and `.exe` engine names.
- An NVIDIA GPU with `nvidia-smi` on the PATH for the VRAM readout. Without it the app still
  works but shows no GPU figures.
- Python 3.10 or newer to run from source.
- At least one engine, downloaded separately.

## Run from source

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python main.py
```

## Build the exe

```powershell
.venv\Scripts\pip install -r requirements-build.txt
.venv\Scripts\activate
.\build.ps1
```

The result is `dist\llm-switchboard\llm-switchboard.exe`. Keep the folder together.

## First run

The panel on the left walks you through the two things the app needs:

![First run: the Get started panel with its two buttons](docs/screenshots/first-run.png)

1. **Choose llama-server.exe…** and pick the file from your llama.cpp download.
2. **Add your models folder…** and pick the folder that holds your models.
3. Select a model, adjust the quick settings, and press **Start server**.

Both can be changed later with **＋** beside *Binary* and with **Folders**.

For NInfer, Strata, or Basalt, switch *Mode* and choose the install folder (or add Basalt /
external Strata configs with **Add…**) on that page. Their Start buttons appear once a folder
or config is set.

## Where settings are kept

`%APPDATA%\llm-switchboard\` holds `settings.json`, the generated `models.ini`, and
`local-llama.json`, a small manifest of what is being served that other local tools can read.
An API key, if you set one, is stored there in plain text.

## Credits

LLM Switchboard is only a front end. The work of running models is done by these projects,
which are separate from this one and have their own licenses:

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** by ggml-org and its contributors:
  `llama-server`, single-model and router mode.
- **[NInfer for Windows](https://github.com/natpate/ninfer-windows)** by natpate: the Windows
  build of NInfer that provides `ninfer-serve.exe`. It is a port of
  **[NInfer](https://github.com/Neroued/ninfer)** by Neroued.
- **[Strata](https://github.com/Niko1221/Strata)** by Niko1221: the Strata engine, its
  installer and its server.
- **[Basalt](https://github.com/jesdga95/basalt)** by jesdga95: the Blackwell-focused Strata
  fork launched via `bin\basalt.exe serve`.

The window is built with [PySide6](https://doc.qt.io/qtforpython-6/) (Qt for Python).

## License

MIT. See [LICENSE](LICENSE).
