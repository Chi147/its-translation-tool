import json
import os
import shlex
import signal
import subprocess
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


CONTROLLER_PORT = 8900

PROJECT_ROOT = Path(__file__).resolve().parent
REALTIME_STT_DIR = PROJECT_ROOT / "RealtimeSTT"
TRANSLATOR_SCRIPT = PROJECT_ROOT / "rt_translate_from_logs.py"

MODES = {
    "fi-en": {
        "label": "Finnish speaker",
        "stt_language": "fi",
        "translator_mode": "fi-en",
    },
    "en-fi": {
        "label": "English speaker",
        "stt_language": "en",
        "translator_mode": "en-fi",
    },
}

pipeline_process = None
current_mode = None


def is_pipeline_running():
    return pipeline_process is not None and pipeline_process.poll() is None


def build_pipeline_command(mode):
    config = MODES[mode]

    translator_path = shlex.quote(str(TRANSLATOR_SCRIPT))

    return (
        "PYTHONUNBUFFERED=1 "
        f"python3 -m RealtimeSTT_server.stt_server "
        f"--language {config['stt_language']} "
        "--faster_whisper_vad_filter "
        "2>&1 | "
        "PYTHONUNBUFFERED=1 "
        f"python3 {translator_path} "
        f"--mode {config['translator_mode']}"
    )


def stop_pipeline():
    global pipeline_process, current_mode

    if not is_pipeline_running():
        pipeline_process = None
        current_mode = None
        return {
            "running": False,
            "message": "No pipeline was running.",
        }

    print("[controller] Stopping pipeline...", flush=True)

    try:
        os.killpg(os.getpgid(pipeline_process.pid), signal.SIGTERM)
        pipeline_process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        print("[controller] Pipeline did not stop in time. Killing...", flush=True)
        os.killpg(os.getpgid(pipeline_process.pid), signal.SIGKILL)
        pipeline_process.wait()
    finally:
        pipeline_process = None
        current_mode = None

    return {
        "running": False,
        "message": "Pipeline stopped.",
    }


def start_pipeline(mode):
    global pipeline_process, current_mode

    if mode not in MODES:
        return {
            "error": f"Invalid mode: {mode}",
            "allowed_modes": list(MODES.keys()),
        }

    if is_pipeline_running():
        return {
            "running": True,
            "mode": current_mode,
            "message": "Pipeline is already running. Use /switch-mode to restart.",
        }

    if not REALTIME_STT_DIR.exists():
        return {
            "error": f"RealtimeSTT folder not found: {REALTIME_STT_DIR}",
        }

    if not TRANSLATOR_SCRIPT.exists():
        return {
            "error": f"Translator script not found: {TRANSLATOR_SCRIPT}",
        }

    command = build_pipeline_command(mode)

    print(f"[controller] Starting pipeline in mode: {mode}", flush=True)
    print(f"[controller] Command: {command}", flush=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    pipeline_process = subprocess.Popen(
        ["bash", "-lc", command],
        cwd=str(REALTIME_STT_DIR),
        env=env,
        preexec_fn=os.setsid,
    )

    time.sleep(1.5)

    if not is_pipeline_running():
        pipeline_process = None
        current_mode = None

        return {
            "running": False,
            "mode": None,
            "error": "Pipeline started but exited immediately. Check the controller terminal logs.",
        }

    current_mode = mode

    return {
        "running": True,
        "mode": current_mode,
        "label": MODES[mode]["label"],
        "message": "Pipeline started.",
    }


def switch_mode(mode):
    stop_pipeline()
    time.sleep(0.5)
    return start_pipeline(mode)


def get_status():
    return {
        "running": is_pipeline_running(),
        "mode": current_mode,
        "label": MODES[current_mode]["label"] if current_mode else None,
        "available_modes": MODES,
    }


class ControllerHandler(BaseHTTPRequestHandler):
    def send_json(self, data, status=200):
        body = json.dumps(data, indent=2).encode("utf-8")

        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))

        # Allow React frontend to call this controller.
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

        self.end_headers()
        self.wfile.write(body)

    def read_json_body(self):
        length = int(self.headers.get("Content-Length", 0))

        if length == 0:
            return {}

        raw_body = self.rfile.read(length).decode("utf-8")
        return json.loads(raw_body)

    def do_OPTIONS(self):
        self.send_json({})

    def do_GET(self):
        if self.path == "/status":
            self.send_json(get_status())
        else:
            self.send_json({"error": "Not found"}, status=404)

    def do_POST(self):
        try:
            body = self.read_json_body()

            if self.path == "/start":
                mode = body.get("mode", "fi-en")
                self.send_json(start_pipeline(mode))

            elif self.path == "/stop":
                self.send_json(stop_pipeline())

            elif self.path == "/switch-mode":
                mode = body.get("mode")
                self.send_json(switch_mode(mode))

            else:
                self.send_json({"error": "Not found"}, status=404)

        except Exception as e:
            self.send_json({"error": str(e)}, status=500)


if __name__ == "__main__":
    print(
        f"[controller] Started on http://0.0.0.0:{CONTROLLER_PORT}",
        flush=True,
    )

    server = HTTPServer(("0.0.0.0", CONTROLLER_PORT), ControllerHandler)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[controller] Shutting down...", flush=True)
        stop_pipeline()
