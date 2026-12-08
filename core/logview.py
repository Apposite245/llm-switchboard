"""The console's readable view: engine output turned into the few lines a person reads.

llama-server prints every launch argument on its own line, slot bookkeeping, and a request's timing over
three lines. The readable view keeps what matters - what loaded, what is ready, how fast each request
ran, what was unloaded, warnings and errors - and says it in one line each. The raw text is kept by the
caller, so switching views loses nothing.

`Summarizer.feed(chunk)` takes text as it arrives (lines may be split across chunks) and returns the
readable text for the complete lines in it.
"""
from __future__ import annotations

import re

# "0.06.194.533 I slot launch_slot_: id  3 | ..."  ->  level, source, message.  A router child's lines
# come prefixed with its port, padded to five characters: "[63393] 0.06.194.533 I ...", "[ 9509] ...".
_LINE = re.compile(r"^(?:\[\s*(?P<port>\d+)\]\s+)?(?:(?P<ts>\d+\.\d+\.\d+\.\d+)\s+)?(?P<level>[DIWE])\s+(?P<rest>.*)$")
_SOURCE = re.compile(r"^(?:\w+\s+)?(?P<func>[\w~:()]+):\s*(?P<msg>.*)$")

_SPAWN = re.compile(r"spawning server instance with name=(?P<name>\S+) on port (?P<port>\d+)")
_STOPPING = re.compile(r"stopping model instance name=(?P<name>\S+)")
_EXITED = re.compile(r"instance name=(?P<name>\S+) exited with status (?P<status>-?\d+)")
_PROMPT = re.compile(r"prompt eval time =\s*(?P<ms>[\d.]+) ms /\s*(?P<n>\d+) tokens.*?(?P<tps>[\d.]+) tokens per second")
_EVAL = re.compile(r"(?<!prompt )\beval time =\s*(?P<ms>[\d.]+) ms /\s*(?P<n>\d+) tokens.*?(?P<tps>[\d.]+) tokens per second")
_DRAFT = re.compile(r"draft acceptance rate = (?P<rate>[\d.]+)")
_RELEASE = re.compile(r"stop processing: n_tokens = (?P<n>\d+), truncated = (?P<t>\d)")
_LISTENING = re.compile(r"listening on (?P<url>\S+)")

# Warnings that repeat on every request or say nothing actionable.
_QUIET_WARNINGS = ("non-consecutive token position", "security: no API key is set",
                   "security: router mode enabled")
_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")
# Strata's / Basalt's server already writes for people; its engine does not.
_STRATA_KEEP = re.compile(r"^(\[strata\]|\[basalt\]|\[server\]|ready:|\s+open http|"
                          r"(?:\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+)?(?:strata|basalt) serve: prompt \d+ tokens|"
                          r"(?:\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+)?(?:strata|basalt) serve: decode expert cache hit rate|"
                          r".*\b(WARNING|ERROR|Error|error:|failed)\b)")


def _seconds(stamp: str) -> float:
    """llama.cpp's elapsed time, "M.SS.mmm.uuu", in seconds."""
    minutes, seconds, ms, us = (int(part) for part in stamp.split("."))
    return minutes * 60 + seconds + ms / 1000 + us / 1_000_000


class Summarizer:
    def __init__(self, engine: str = "llama"):
        self.engine = engine
        self._partial = ""
        self._prompt: dict[str, str] = {}    # port -> the prompt half of a request's timing line
        self._draft: dict[str, str] = {}
        self._last_warning = ""
        self._names: dict[str, str] = {}     # a router child's port -> the model it serves

    def feed(self, chunk: str) -> str:
        text = self._partial + chunk
        lines = text.split("\n")
        self._partial = lines.pop()          # an unfinished line waits for the next chunk
        out = [line for raw in lines if (line := self.line(raw.rstrip("\r"))) is not None]
        return "".join(line + "\n" for line in out)

    def line(self, raw: str) -> str | None:
        """The readable form of one raw line, or None to hide it."""
        raw = _ANSI.sub("", raw)
        if not raw.strip():
            return None
        if raw.startswith("[switchboard]"):
            return raw
        if self.engine == "strata":
            return raw if _STRATA_KEEP.match(raw) else None
        if self.engine != "llama":
            return raw
        m = _LINE.match(raw)
        if not m:
            return None                       # launch arguments and other continuation lines
        level, rest, port = m["level"], m["rest"], m["port"] or ""
        src = _SOURCE.match(rest)
        msg = src["msg"] if src else rest

        if s := _EXITED.search(msg):
            # Prune per-port state for the exited child so long router sessions don't leak memory.
            exited_ports = [p for p, n in self._names.items() if n == s["name"]]
            for p in exited_ports:
                self._names.pop(p, None)
                self._prompt.pop(p, None)
                self._draft.pop(p, None)
            if s["status"] != "0":
                return f"✖ {s['name']} stopped with status {s['status']}"
            return f"  {s['name']} unloaded"
        if level == "E":
            return f"✖ {msg}"
        # --sleep-park (llamacpp-park build): the weights wait in RAM while the model sleeps
        func = src["func"] if src else ""
        if func == "park":
            return f"  weights parked in RAM: {msg.replace(' to pinned host memory', '')}"
        if func == "unpark":
            return f"  weights back on the GPU: {msg.replace(' back to the device', '')}"
        if msg.startswith(("projector parked in pinned host memory", "projector back on the device")):
            return "  " + msg.replace("pinned host memory", "RAM").replace("the device", "the GPU")
        if "server is entering sleeping state" in msg:
            return f"⏸ {self._names.get(port, 'Model')} asleep"
        if "server is exiting sleeping state" in msg:
            return f"▶ Waking {self._names.get(port, 'model')}"
        if level == "W":
            if any(q in msg for q in _QUIET_WARNINGS) or msg == self._last_warning:
                return None
            self._last_warning = msg
            return f"⚠ {msg}"

        if s := _SPAWN.search(msg):
            self._names[s["port"]] = s["name"]
            return f"▶ Loading {s['name']}"
        if s := _STOPPING.search(msg):
            return f"■ Unloading {s['name']}"
        if "llama_server: model loaded" in rest:
            # A server's timestamps count from its own start, so this one is the load time.
            took = f" in {_seconds(m['ts']):.2f} s" if m["ts"] else ""
            return f"✔ {self._names.get(port, 'Model')} loaded{took}"
        if s := _LISTENING.search(msg):
            return None if port else f"✔ Router listening on {s['url']}"
        if s := _PROMPT.search(msg):
            self._prompt[port] = f"prompt {int(s['n']):,} tok at {float(s['tps']):,.0f} tok/s"
            return None
        if s := _DRAFT.search(msg):
            self._draft[port] = f", drafts {float(s['rate']) * 100:.0f}% accepted"
            return None
        if s := _EVAL.search(msg):
            prompt = self._prompt.pop(port, "")
            draft = self._draft.pop(port, "")
            out = f"{int(s['n']):,} tok at {float(s['tps']):.1f} tok/s"
            return f"  Request: {prompt + ' · ' if prompt else ''}output {out}{draft}"
        if (s := _RELEASE.search(msg)) and s["t"] == "1":
            return "⚠ the prompt was cut to fit the context"
        if "starting server in router mode" in msg:
            return "Router started: models load when a request names them"
        return None
