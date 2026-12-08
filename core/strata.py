"""Strata engine: launches Strata's own serve/server.py with a config its setup wrote.

Strata is a separate MoE engine (strata.exe) behind a Python front-end. Its setup writes one
strata-<model>.json per installed model, holding the engine flags; Switchboard only picks a
config and a port and runs the same command the setup's run-*.bat does. Strata's settings
stay Strata's: change them with its own tools.

It needs nearly the whole GPU and most of system RAM, so the window asks before starting it
beside llama.cpp or NInfer.

Basalt, a Strata fork, runs here too. Its config (version 2) lists the model under "models" and
is started through Basalt's own launcher, bin\\basalt.exe serve, from the folder holding the
config. It takes the same port and is treated as Strata everywhere else.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import router

DEFAULT_DIR = ""  # nothing assumed: set on the Strata page, or through STRATA_DIR
DEFAULT_PORT = 8097  # the setup's run-*.bat port; clear of the router (8080) and NInfer (8082)
SERVER_SCRIPT = Path("serve") / "server.py"
VENV_PYTHON = Path(".venv") / "Scripts" / "python.exe"
BASALT_BIN = Path("bin") / "basalt.exe"


def env_dir() -> str:
    return os.environ.get("STRATA_DIR", DEFAULT_DIR)


def python_path(folder: str | Path) -> Path:
    return Path(folder) / VENV_PYTHON


def server_path(folder: str | Path) -> Path:
    return Path(folder) / SERVER_SCRIPT


def configs(folder: str | Path) -> list[Path]:
    if not str(folder).strip():
        return []  # no folder chosen yet; "" would otherwise mean the working directory
    try:
        return sorted(p for p in Path(folder).glob("strata-*.json") if p.is_file())
    except OSError:
        return []


def read_config(path: str | Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))  # Notepad adds a BOM
    except (OSError, ValueError):
        return {}


def basalt_model(cfg: dict) -> dict | None:
    """The first model of a Basalt config, or None for a Strata config."""
    models = cfg.get("models")
    return models[0] if isinstance(models, list) and models and isinstance(models[0], dict) else None


def model_name(cfg: dict) -> str:
    model = basalt_model(cfg)
    if model is not None:
        return str(model.get("alias") or Path(str(model.get("model") or "")).stem)
    return str(cfg.get("model_name") or "")


def has_vision(cfg: dict) -> bool:
    model = basalt_model(cfg)
    if model is not None:
        return model.get("vision") not in (None, False, "off", "")
    return bool(cfg.get("vision"))


def install_dir(config: str | Path | None, fallback: str) -> str:
    """The Strata install that runs a config. Strata's setup sets the config's `cwd` to its own
    install folder, so configs written by different Strata builds each run with their own
    server.py; the page's folder is only used when `cwd` holds no Strata. A Basalt config runs
    from its own folder."""
    cfg = read_config(config) if config else {}
    if basalt_model(cfg) is not None:
        return str(Path(config).parent)
    cwd = str(cfg.get("cwd") or "")
    return cwd if cwd and server_path(cwd).is_file() else fallback


def publish_configs(paths: list[Path]) -> None:
    """Advertise the configs under "strata" in local-llama.json, so other local tools can offer
    them and start one through the control API's /strata/start."""
    entries = []
    for path in paths:
        cfg = read_config(path)
        entries.append({"config": str(path), "name": model_name(cfg) or path.stem,
                        "vision": has_vision(cfg)})
    with router.MANIFEST_LOCK:
        manifest_path = router.manifest_path()
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = {"version": 1, "models": []}
        if manifest.get("strata") != entries:
            manifest["strata"] = entries
            manifest["generated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            router.write_if_changed(manifest_path, json.dumps(manifest, indent=2))


def engine_arg(cfg: dict, flag: str) -> str:
    model = basalt_model(cfg)
    if model is not None:   # Basalt keys are the flag names without the dashes
        value = model.get(flag.lstrip("-"))
        return "" if value is None else str(value)
    args = [str(a) for a in cfg.get("args") or []]
    if flag in args[:-1]:
        nxt = args[args.index(flag) + 1]
        return "" if nxt.startswith("-") else nxt
    return ""


def build_argv(folder: str | Path, config: str | Path, port: int) -> list[str]:
    if basalt_model(read_config(config)) is not None:
        return [str(Path(folder) / BASALT_BIN), "serve", "--config", str(config),
                "--python", str(python_path(folder)), "--port", str(int(port))]
    # -u: unbuffered, so the console shows load progress as it happens. -X utf8: a piped
    # stdout on Windows is otherwise cp1252, and the server prints characters it cannot encode.
    return [str(python_path(folder)), "-X", "utf8", "-u", str(server_path(folder)),
            "--engine", "strata", "--config", str(config), "--port", str(int(port))]


def base_url(config: str | Path | None, port: int) -> str:
    cfg = read_config(config) if config else {}
    host = str(cfg.get("host") or (cfg.get("server") or {}).get("host") or "127.0.0.1")
    host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    return f"http://{host}:{int(port)}"


def served_model_id(url: str, timeout: float = 3.0) -> str:
    try:
        with urllib.request.urlopen(f"{url}/v1/models", timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        return str((data.get("data") or [{}])[0].get("id") or "")
    except (urllib.error.URLError, OSError, ValueError, IndexError):
        return ""
