#!/usr/bin/env python3
"""
ITS Translation Backend Controller

Recommended project layout:

its-translation-tool/
├── controller_server.py
├── rt_translate_from_logs.py
├── RealtimeSTT/
│   └── ...
└── experiments/
    ├── growing_v3_gpt.py
    └── growing_v2.py

Endpoints
---------
GET  /status
POST /switch-engine   {"engine": "gpt" | "qwen" | "helsinki"}
POST /switch-mode     {"mode": "fi-en" | "en-fi"}
POST /stop

Important
---------
- GPT and Qwen are standalone backends.
  They start their own Whisper/audio/translation websocket servers.
- Helsinki uses:
      cd RealtimeSTT
      python3 -m RealtimeSTT_server.stt_server --faster_whisper_vad_filter 2>&1 |
      python ../rt_translate_from_logs.py --provider helsinki --mode fi-en
"""

from __future__ import annotations

import json
import asyncio
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import websockets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional


# ============================================================
# Controller configuration
# ============================================================

HOST = os.getenv("CONTROLLER_HOST", "0.0.0.0")
PORT = int(os.getenv("CONTROLLER_PORT", "7000"))

BASE_DIR = Path(__file__).resolve().parent

TRANSLATION_DIR = BASE_DIR / "translation"
REALTIME_STT_DIR = BASE_DIR / "translation" / "RealtimeSTT"

GPT_SCRIPT = TRANSLATION_DIR / "gpt_translator.py"
QWEN_SCRIPT = TRANSLATION_DIR / "qwen_translator.py"
HELSINKI_SCRIPT = TRANSLATION_DIR / "helsinki_translator.py"

# Use the same Python interpreter that launches this controller.
# If you normally activate your project venv first, this will use that venv.
PYTHON = os.getenv("PYTHON_EXECUTABLE", sys.executable)

# Ports currently owned by the translation backends.
BACKEND_PORTS = (8888, 6006, 8899)

VALID_ENGINES = {"gpt", "qwen", "helsinki"}
VALID_MODES = {"fi-en", "en-fi"}

ENGINE_LABELS = {
    "gpt": "GPT",
    "qwen": "Qwen",
    "helsinki": "Helsinki-NLP",
}


# ============================================================
# Runtime state
# ============================================================

state_lock = threading.RLock()
backend_operation_lock = threading.RLock()

backend_process: Optional[subprocess.Popen] = None
active_engine: Optional[str] = None
active_mode: str = "fi-en"
started_at: Optional[float] = None
last_error: Optional[str] = None
backend_state: str = "stopped"  # stopped | starting | ready | error


# ============================================================
# Helpers
# ============================================================

def check_required_paths() -> None:
    required = {
        "GPT backend": GPT_SCRIPT,
        "Qwen backend": QWEN_SCRIPT,
        "Helsinki translator": HELSINKI_SCRIPT,
        "RealtimeSTT folder": REALTIME_STT_DIR,
    }

    missing = []

    for label, path in required.items():
        if not path.exists():
            missing.append(f"{label}: {path}")

    if missing:
        print("[controller] WARNING: some expected paths do not exist:", flush=True)
        for item in missing:
            print(f"  - {item}", flush=True)


def process_running() -> bool:
    return backend_process is not None and backend_process.poll() is None


def port_is_open(port: int) -> bool:
    """Check LISTEN state without connecting, so websocket servers see no fake handshakes."""
    wanted = f"{port:04X}"
    for proc_file in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(proc_file, "r", encoding="utf-8") as f:
                next(f, None)
                for line in f:
                    parts = line.split()
                    if len(parts) < 4:
                        continue
                    local = parts[1]
                    state = parts[3]
                    if state == "0A" and local.rsplit(":", 1)[-1].upper() == wanted:
                        return True
        except Exception:
            pass
    return False


def all_backend_ports_open() -> bool:
    return all(port_is_open(port) for port in BACKEND_PORTS)


async def _send_mode_to_live_backend(mode: str) -> dict:
    async with websockets.connect("ws://127.0.0.1:6006", open_timeout=3, close_timeout=1) as ws:
        await ws.send(json.dumps({"type": "set_mode", "mode": mode}))
        raw = await asyncio.wait_for(ws.recv(), timeout=3)
        return json.loads(raw)


def send_mode_to_live_backend(mode: str) -> dict:
    return asyncio.run(_send_mode_to_live_backend(mode))


def _watch_backend_ready(process: subprocess.Popen, engine: str, timeout: float = 90.0) -> None:
    global backend_state, last_error
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with state_lock:
            if backend_process is not process:
                return
        code = process.poll()
        if code is not None:
            with state_lock:
                if backend_process is process:
                    backend_state = "error"
                    last_error = f"{ENGINE_LABELS[engine]} exited during startup with code {code}"
            return
        if all_backend_ports_open():
            with state_lock:
                if backend_process is process:
                    backend_state = "ready"
                    last_error = None
            print(f"[controller] {ENGINE_LABELS[engine]} READY", flush=True)
            return
        time.sleep(0.25)
    with state_lock:
        if backend_process is process:
            backend_state = "error"
            last_error = f"{ENGINE_LABELS[engine]} did not become ready within {timeout:.0f}s"


def wait_for_ports_to_close(timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        if not any(port_is_open(port) for port in BACKEND_PORTS):
            return
        time.sleep(0.1)


def build_command(engine: str, mode: str):
    """
    Returns:
        command
        use_shell
        working_directory
    """

    if engine == "gpt":
        return (
            [PYTHON, str(GPT_SCRIPT)],
            False,
            BASE_DIR,
        )

    if engine == "qwen":
        return (
            [PYTHON, str(QWEN_SCRIPT)],
            False,
            BASE_DIR,
        )

    if engine == "helsinki":
        # This reproduces the command you were using:
        #
        # cd RealtimeSTT
        # python3 -m RealtimeSTT_server.stt_server \
        #   --faster_whisper_vad_filter 2>&1 |
        # python ../rt_translate_from_logs.py \
        #   --provider helsinki --mode fi-en
        #
        # We use absolute paths so it keeps working even if the controller
        # is started from another directory.

        python_cmd = shlex.quote(PYTHON)
        helsinki_script = shlex.quote(str(HELSINKI_SCRIPT))

        command = (
            f"{python_cmd} -m RealtimeSTT_server.stt_server "
            f"--faster_whisper_vad_filter --language {shlex.quote(mode.split('-')[0])} "
            f"2>&1 | "
            f"{python_cmd} {helsinki_script} "
            f"--provider helsinki "
            f"--mode {shlex.quote(mode)}"
        )

        return (
            command,
            True,
            REALTIME_STT_DIR,
        )

    raise ValueError(f"Unknown engine: {engine}")


# ============================================================
# Backend process management
# ============================================================

def stop_backend() -> dict:
    global backend_process
    global active_engine
    global started_at
    global backend_state

    with state_lock:
        process = backend_process
        old_engine = active_engine

        if process is None or process.poll() is not None:
            backend_process = None
            active_engine = None
            started_at = None
            backend_state = "stopped"

            return {
                "stopped": True,
                "engine": old_engine,
                "message": "No backend was running.",
            }

        pid = process.pid

        print(
            f"[controller] stopping "
            f"{ENGINE_LABELS.get(old_engine, old_engine)} "
            f"(pid={pid})",
            flush=True,
        )

        try:
            # All backends are started in a new process session.
            # Killing the process group also kills the Helsinki pipe children.
            os.killpg(os.getpgid(pid), signal.SIGTERM)

        except ProcessLookupError:
            pass

        except Exception as exc:
            print(
                f"[controller] process-group terminate failed: {exc}",
                flush=True,
            )

            try:
                process.terminate()
            except Exception:
                pass

        try:
            process.wait(timeout=5)

        except subprocess.TimeoutExpired:
            print(
                "[controller] backend did not stop in time; killing it",
                flush=True,
            )

            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass

            try:
                process.wait(timeout=2)
            except Exception:
                pass

        backend_process = None
        active_engine = None
        started_at = None
        backend_state = "stopped"

    # Important when switching from GPT/Qwen/Helsinki:
    # wait until 8888 / 6006 / 8899 are released before starting next backend.
    wait_for_ports_to_close()

    return {
        "stopped": True,
        "engine": old_engine,
        "message": "Backend stopped.",
    }


def start_backend(engine: str, mode: str) -> dict:
    global backend_process
    global active_engine
    global active_mode
    global started_at
    global last_error

    # Only ONE backend start/switch operation may happen at a time.
    #
    # This prevents two simultaneous /switch-engine requests from
    # starting two copies of GPT.
    with backend_operation_lock:

        engine = engine.strip().lower()
        mode = mode.strip().lower()

        if engine not in VALID_ENGINES:
            raise ValueError(
                f"engine must be one of: {sorted(VALID_ENGINES)}"
            )

        if mode not in VALID_MODES:
            raise ValueError(
                f"mode must be one of: {sorted(VALID_MODES)}"
            )

        # Maybe another request already finished starting exactly
        # this backend while this request was waiting for the lock.
        with state_lock:
            if (
                process_running()
                and active_engine == engine
                and active_mode == mode
            ):
                print(
                    f"[controller] {ENGINE_LABELS[engine]} "
                    f"already running in mode={mode}; skipping duplicate start",
                    flush=True,
                )

                return status_payload()

        # Stop the backend that the controller currently owns.
        stop_backend()

        # CRITICAL:
        # If ports are STILL occupied now, they belong to some stale /
        # unmanaged backend process. Do NOT launch another backend.
        busy_ports = [
            port
            for port in BACKEND_PORTS
            if port_is_open(port)
        ]

        if busy_ports:
            last_error = (
                "Cannot start backend because ports are already in use: "
                + ", ".join(str(port) for port in busy_ports)
            )

            print(
                f"[controller] {last_error}",
                flush=True,
            )

            raise RuntimeError(last_error)

        command, use_shell, working_directory = build_command(
            engine,
            mode,
        )

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["TRANSLATION_MODE"] = mode

        print(
            f"[controller] starting {ENGINE_LABELS[engine]}",
            flush=True,
        )

        print(
            f"[controller] mode={mode}",
            flush=True,
        )

        print(
            f"[controller] cwd={working_directory}",
            flush=True,
        )

        print(
            f"[controller] command={command}",
            flush=True,
        )

        try:
            process = subprocess.Popen(
                command,
                cwd=str(working_directory),
                env=env,
                shell=use_shell,
                start_new_session=True,
            )

        except Exception as exc:
            last_error = str(exc)
            raise

        # Catch immediate import/path/config errors.
        time.sleep(0.8)

        return_code = process.poll()

        if return_code is not None:
            last_error = (
                f"{ENGINE_LABELS[engine]} exited during startup "
                f"with code {return_code}"
            )

            raise RuntimeError(last_error)

        with state_lock:
            backend_process = process
            active_engine = engine
            active_mode = mode
            started_at = time.time()
            last_error = None

        return status_payload()


def switch_engine(engine: str) -> dict:
    return start_backend(engine, active_mode)


def switch_mode(mode: str) -> dict:
    global active_mode, last_error

    mode = mode.strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of: {sorted(VALID_MODES)}")

    if active_engine is None:
        active_mode = mode
        return status_payload()

    if mode == active_mode:
        return status_payload()

    # GPT/Qwen keep Whisper + translator loaded. Only change runtime mode.
    if active_engine in {"gpt", "qwen"}:
        if not process_running():
            raise RuntimeError(
                f"{ENGINE_LABELS[active_engine]} process is not running"
            )

        if not port_is_open(6006):
            raise RuntimeError(
                f"{ENGINE_LABELS[active_engine]} control port 6006 is not ready"
            )

        reply = send_mode_to_live_backend(mode)
        
        if reply.get("type") == "mode_error" or reply.get("error"):
            raise RuntimeError(reply.get("error", "backend rejected mode switch"))
        active_mode = mode
        last_error = None
        result = status_payload()
        result["mode_switched_live"] = True
        return result

    # Helsinki's RealtimeSTT language is fixed at process launch, so it still restarts.
    result = start_backend(active_engine, mode)
    result["mode_switched_live"] = False
    result["restarted"] = True
    return result


# ============================================================
# Status
# ============================================================

def status_payload() -> dict:
    running = process_running()

    ports = {
        str(port): port_is_open(port)
        for port in BACKEND_PORTS
    }

    all_ports_healthy = all(ports.values())

    # One clear live state.
    if not running:
        live_state = "stopped"

    elif backend_state == "error":
        live_state = "error"

    elif backend_state == "starting":
        live_state = "starting"

    elif backend_state == "ready" and not all_ports_healthy:
        live_state = "degraded"

    else:
        live_state = "ready"

    uptime = None
    if running and started_at is not None:
        uptime = round(time.time() - started_at, 1)

    return {
        "running": running,
        "state": live_state,
        "ready": live_state == "ready",

        "engine": active_engine,

        "engine_label": (
            ENGINE_LABELS.get(active_engine)
            if active_engine
            else None
        ),

        "mode": active_mode,

        "label": (
            f"{ENGINE_LABELS.get(active_engine)} · {active_mode}"
            if running and active_engine
            else "Stopped"
        ),

        "pid": (
            backend_process.pid
            if running and backend_process
            else None
        ),

        "uptime_seconds": uptime,
        "last_error": last_error,

        "paths": {
            "base": str(BASE_DIR),
            "gpt": str(GPT_SCRIPT),
            "qwen": str(QWEN_SCRIPT),
            "helsinki": str(HELSINKI_SCRIPT),
            "realtime_stt": str(REALTIME_STT_DIR),
        },

        "ports": ports,
    }
    
# ============================================================
# HTTP API
# ============================================================

class ControllerHandler(BaseHTTPRequestHandler):
    server_version = "ITSTranslationController/1.1"

    def _add_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type",
        )
        self.send_header(
            "Access-Control-Allow-Methods",
            "GET, POST, OPTIONS",
        )

    def _send_json(self, status_code: int, payload: dict):
        body = json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ).encode("utf-8")

        self.send_response(status_code)
        self._add_cors_headers()

        self.send_header(
            "Content-Type",
            "application/json; charset=utf-8",
        )

        self.send_header(
            "Content-Length",
            str(len(body)),
        )

        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(
            self.headers.get("Content-Length", "0")
        )

        if length <= 0:
            return {}

        raw = self.rfile.read(length)

        return json.loads(
            raw.decode("utf-8")
        )

    def do_OPTIONS(self):
        self.send_response(204)
        self._add_cors_headers()
        self.end_headers()

    def do_GET(self):
        path = self.path.rstrip("/")

        if path == "/status":
            self._send_json(
                200,
                status_payload(),
            )
            return

        self._send_json(
            404,
            {
                "error": "Not found",
                "available_endpoints": [
                    "GET /status",
                    "POST /switch-engine",
                    "POST /switch-mode",
                    "POST /stop",
                ],
            },
        )

    def do_POST(self):
        global last_error

        path = self.path.rstrip("/")

        try:
            payload = self._read_json()

            if path == "/switch-engine":
                engine = str(
                    payload.get("engine", "")
                ).lower()

                result = switch_engine(engine)

                self._send_json(
                    200,
                    result,
                )
                return

            if path == "/switch-mode":
                mode = str(
                    payload.get("mode", "")
                ).lower()

                result = switch_mode(mode)

                self._send_json(
                    200,
                    result,
                )
                return

            if path == "/stop":
                result = stop_backend()

                self._send_json(
                    200,
                    result,
                )
                return

            self._send_json(
                404,
                {"error": "Not found"},
            )

        except ValueError as exc:
            self._send_json(
                400,
                {
                    "error": str(exc),
                    **status_payload(),
                },
            )

        except Exception as exc:
            last_error = str(exc)

            print(
                f"[controller error] {exc}",
                flush=True,
            )

            self._send_json(
                500,
                {
                    "error": str(exc),
                    **status_payload(),
                },
            )

    def log_message(self, fmt, *args):
        print(
            f"[controller http] "
            f"{self.client_address[0]} "
            f"{fmt % args}",
            flush=True,
        )


# ============================================================
# Main
# ============================================================

def main():
    check_required_paths()

    print("", flush=True)
    print("======================================", flush=True)
    print(" ITS Translation Controller", flush=True)
    print("======================================", flush=True)

    print(
        f"[controller] project root : {BASE_DIR}",
        flush=True,
    )

    print(
        f"[controller] GPT backend  : {GPT_SCRIPT}",
        flush=True,
    )

    print(
        f"[controller] Qwen backend : {QWEN_SCRIPT}",
        flush=True,
    )

    print(
        f"[controller] Helsinki     : {HELSINKI_SCRIPT}",
        flush=True,
    )

    print(
        f"[controller] RealtimeSTT  : {REALTIME_STT_DIR}",
        flush=True,
    )

    print(
        f"[controller] HTTP API     : "
        f"http://{HOST}:{PORT}",
        flush=True,
    )

    print("", flush=True)

    server = ThreadingHTTPServer(
        (HOST, PORT),
        ControllerHandler,
    )

    try:
        server.serve_forever()

    except KeyboardInterrupt:
        print(
            "\n[controller] shutting down",
            flush=True,
        )

    finally:
        stop_backend()
        server.server_close()


if __name__ == "__main__":
    main()
