"""Process control, binary discovery and machine state (GPU, ports, stray servers)."""
from __future__ import annotations

import json
import re
import socket
import subprocess
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal

CREATE_NO_WINDOW = 0x08000000
SERVER_EXE = "llama-server.exe"
NINFER_EXE = "ninfer-serve.exe"
BASALT_EXE = "basalt.exe"

STATE_STOPPED = "stopped"
STATE_STARTING = "starting"
STATE_READY = "ready"
STATE_STOPPING = "stopping"

# Matches llama-server's actual HTTP-listening announcement while ignoring error lines.
_READY_RE = re.compile(
    r"^(?!.*\b(?:error|failed|fatal|cannot)\b).*(?:server is listening on|HTTP server listening|listening on http://)",
    re.I,
)


def _run(args: list[str], timeout: int = 15) -> str:
    try:
        proc = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=timeout, creationflags=CREATE_NO_WINDOW)
        return proc.stdout or ""
    except (OSError, subprocess.SubprocessError):
        return ""


# ---------------------------------------------------------------- machine state
@dataclass
class GpuInfo:
    index: int
    name: str
    total_mb: int
    used_mb: int

    @property
    def free_mb(self) -> int:
        return max(0, self.total_mb - self.used_mb)


def gpu_info() -> list[GpuInfo]:
    out = _run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used",
                "--format=csv,noheader,nounits"], timeout=10)
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4 and parts[0].isdigit():
            gpus.append(GpuInfo(int(parts[0]), parts[1], int(parts[2]), int(parts[3])))
    return gpus


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    bind_host = "127.0.0.1" if host in ("0.0.0.0", "", "localhost") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
        try:
            sock.bind((bind_host, port))
        except OSError:
            return True
    if host in ("0.0.0.0", "", "127.0.0.1", "localhost"):
        try:
            with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock6:
                if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                    sock6.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                sock6.bind(("::1", port))
        except OSError:
            # Only treat IPv6 bind failure as in-use if IPv6 loopback is reachable.
            try:
                with socket.create_connection(("::1", port), timeout=0.05):
                    return True
            except OSError:
                pass
    return False


@dataclass
class ExternalServer:
    pid: int
    port: int | None
    model: str
    command: str
    parent_pid: int = 0
    owner_pid: int = 0

    @property
    def label(self) -> str:
        name = Path(self.model).name if self.model else "unknown model"
        where = f":{self.port}" if self.port else ""
        return f"PID {self.pid}{where}  ·  {name}"


def running_servers() -> list[ExternalServer]:
    """Every llama-server / ninfer-serve / Strata / Basalt server on the machine,
    including ones we did not start."""
    ps_cmd = (
        f"Get-CimInstance Win32_Process -Filter "
        f"\"Name='{SERVER_EXE}' OR Name='{NINFER_EXE}' OR Name='{BASALT_EXE}' OR Name='python.exe'\" "
        "| Where-Object { "
        "$_.Name -ne 'python.exe' -or "
        "($_.CommandLine -match 'serve[\\\\/]server\\.py' -and $_.CommandLine -match 'strata') -or "
        "($_.CommandLine -match '-m\\s+serve\\.server' -and $_.CommandLine -match 'basalt') "
        "} "
        "| Select-Object ProcessId,ParentProcessId,Name,CommandLine | ConvertTo-Json -Compress"
    )
    out = _run(["powershell", "-NoProfile", "-NonInteractive", "-InputFormat", "None",
                "-Command", ps_cmd], timeout=20)
    if not out.strip():
        return []
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return []
    if isinstance(data, dict):
        data = [data]

    parent_of: dict[int, int] = {}
    name_of: dict[int, str] = {}
    for item in data:
        pid = int(item.get("ProcessId", 0))
        ppid = int(item.get("ParentProcessId", 0))
        if pid:
            parent_of[pid] = ppid
            name_of[pid] = str(item.get("Name") or "").lower()

    def root_owner(pid: int) -> int:
        # Walk up through matched parents (e.g., basalt.exe --serve -> python.exe -m serve.server -> basalt.exe serve).
        cur = pid
        seen = {cur}
        while cur in parent_of and parent_of[cur] in parent_of and parent_of[cur] not in seen:
            cur = parent_of[cur]
            seen.add(cur)
        return cur

    servers = []
    for item in data:
        pid = int(item.get("ProcessId", 0))
        ppid = int(item.get("ParentProcessId", 0))
        name = str(item.get("Name") or "").lower()
        cmd = item.get("CommandLine") or ""
        owner = root_owner(pid)
        # Hide intermediate python.exe wrappers (including Windows uv venv shims that chain
        # basalt.exe serve -> .venv\python.exe -> uv\python.exe -> basalt.exe --serve, or
        # Strata's .venv\python.exe -> uv\python.exe) when their ancestor is already listed.
        if name == "python.exe" and owner != pid and name_of.get(owner) in (BASALT_EXE.lower(), "python.exe"):
            continue
        port = re.search(r"--port\s+(\d+)", cmd)
        # ninfer-serve takes the artifact positionally; Strata/Basalt take --config.
        model = (re.search(r"(?:--model|-m|--config)\s+(\"[^\"]+\"|\S+)", cmd)
                 or re.search(r"(\"[^\"]+\.ninfer\"|\S+\.ninfer)", cmd))
        servers.append(ExternalServer(
            pid=pid,
            port=int(port.group(1)) if port else None,
            model=(model.group(1).strip('"') if model else ""),
            command=cmd,
            parent_pid=ppid,
            owner_pid=owner,
        ))
    return servers


def kill_pid(pid: int, tree: bool = True) -> bool:
    # /T matters for router mode: children are separate llama-server processes that
    # otherwise survive their parent and keep the model's VRAM.
    args = ["taskkill", "/PID", str(pid), "/F"] + (["/T"] if tree else [])
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=15,
                              creationflags=CREATE_NO_WINDOW)
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def find_binaries(search_dirs: list[str] | list[Path]) -> list[Path]:
    """llama-server.exe under each search dir (one level of subfolders)."""
    found: list[Path] = []
    seen = set()
    for raw in search_dirs:
        base = Path(raw)
        if not base.exists():
            continue
        candidates = [base / SERVER_EXE, *base.glob(f"*/{SERVER_EXE}"), *base.glob(f"*/*/{SERVER_EXE}")]
        for path in candidates:
            key = str(path).lower()
            if path.is_file() and key not in seen:
                seen.add(key)
                found.append(path)
    return found


def binary_version(binary: str | Path) -> str:
    try:
        proc = subprocess.run([str(binary), "--version"], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, timeout=60,
                              creationflags=CREATE_NO_WINDOW)
        out = proc.stdout or ""
    except (OSError, subprocess.SubprocessError):
        return ""
    match = re.search(r"version:\s*(\S+)", out)
    return match.group(1) if match else ""


# ---------------------------------------------------------------- our server
class ServerProcess(QObject):
    """One server child process (llama-server, ninfer-serve, or Strata), output streamed as signals."""

    log = Signal(str)
    state_changed = Signal(str)
    _health_ready = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._proc: QProcess | None = None
        self._state = STATE_STOPPED
        self.argv: list[str] = []
        self._health_url = ""
        self._health_in_flight = False
        # ninfer-serve and Strata have no fixed "listening" line, so readiness is their /health.
        self._health_timer = QTimer(self)
        self._health_timer.setInterval(1000)
        self._health_timer.timeout.connect(self._poll_health)
        self._health_ready.connect(self._on_health_ready)

    @property
    def state(self) -> str:
        return self._state

    @property
    def running(self) -> bool:
        return self._state in (STATE_STARTING, STATE_READY, STATE_STOPPING)

    @property
    def pid(self) -> int:
        return int(self._proc.processId()) if self._proc else 0

    def _set_state(self, state: str) -> None:
        if state != self._state:
            self._state = state
            self.state_changed.emit(state)

    def start(self, argv: list[str], health_url: str = "", cwd: str = "",
              extra_env: dict[str, str] | None = None) -> None:
        if self.running:
            return
        if self._proc is not None:  # left over from a start that failed
            self._proc.deleteLater()
        self.argv = list(argv)
        self._health_url = health_url
        self._health_in_flight = False
        if health_url:
            self._health_timer.start()
        self._proc = QProcess(self)
        self._proc.setProcessChannelMode(QProcess.MergedChannels)
        self._proc.setWorkingDirectory(cwd or str(Path(argv[0]).parent))
        if extra_env:
            env = QProcessEnvironment.systemEnvironment()
            for key, value in extra_env.items():
                env.insert(key, value)
            self._proc.setProcessEnvironment(env)
        self._proc.readyReadStandardOutput.connect(self._drain)
        self._proc.finished.connect(self._on_finished)
        self._proc.errorOccurred.connect(self._on_error)
        self.log.emit(f"$ {' '.join(argv)}\n")
        self._proc.start(argv[0], argv[1:])
        self._set_state(STATE_STARTING)

    def stop(self, wait: bool = False) -> None:
        """Stop the server and everything it started. Returns at once unless `wait` is set;
        the state changes to stopped when the process has gone."""
        if not self._proc or not self.running:
            return
        self._health_timer.stop()
        self._set_state(STATE_STOPPING)
        proc = self._proc
        pid = self.pid
        if wait:
            if pid:
                kill_pid(pid, tree=True)
            if self._proc is proc and not proc.waitForFinished(5000):
                proc.kill()
                proc.waitForFinished(3000)
            return
        if pid:
            # taskkill /T takes the whole tree: in router mode the models are separate child
            # processes that would otherwise outlive the router and keep their VRAM.
            threading.Thread(target=kill_pid, args=(pid, True), daemon=True).start()
            QTimer.singleShot(5000, lambda p=proc: self._kill_if_still_running(p))
        else:
            proc.kill()

    def _kill_if_still_running(self, target: QProcess) -> None:
        if self._proc is target and self._state == STATE_STOPPING:
            target.kill()

    def _drain(self) -> None:
        if not self._proc:
            return
        text = bytes(self._proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        if not text:
            return
        self.log.emit(text)
        # Only fall back to stdout readiness when no /health endpoint is configured.
        if self._state == STATE_STARTING and not self._health_url:
            for line in text.splitlines():
                if _READY_RE.search(line):
                    self._set_state(STATE_READY)
                    break

    def _poll_health(self) -> None:
        if self._state != STATE_STARTING or not self._health_url:
            self._health_timer.stop()
            return
        if self._health_in_flight:
            return
        proc = self._proc
        url = f"{self._health_url}/health"
        self._health_in_flight = True

        def check() -> None:
            healthy = False
            try:
                with urllib.request.urlopen(url, timeout=0.6) as response:
                    healthy = response.status == 200
            except (urllib.error.URLError, OSError, ValueError):
                healthy = False
            finally:
                self._health_in_flight = False
            if healthy:
                self._health_ready.emit(proc)

        threading.Thread(target=check, daemon=True).start()

    def _on_health_ready(self, proc: object) -> None:
        if self._proc is proc and self._state == STATE_STARTING:
            self._health_timer.stop()
            self._set_state(STATE_READY)

    def _on_error(self, error) -> None:
        if error == QProcess.FailedToStart:
            self._health_timer.stop()
            self.log.emit("\n[switchboard] failed to start - check the binary path.\n")
            self._set_state(STATE_STOPPED)

    def _on_finished(self, code: int, _status) -> None:
        self._health_timer.stop()
        self.log.emit(f"\n[switchboard] {Path(self.argv[0]).name if self.argv else 'server'} exited with code {code}\n")
        proc, self._proc = self._proc, None
        if proc is not None:
            proc.deleteLater()
        self._set_state(STATE_STOPPED)
