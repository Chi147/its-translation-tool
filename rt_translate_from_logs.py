import re
import sys
import torch
import asyncio
import json
import threading
import websockets

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# =========================
# Translation WebSocket
# =========================

TRANSLATION_PORT = 8899

translation_clients = set()
translation_loop = None


async def translation_handler(websocket):
    print("[translator websocket] UI client connected", flush=True)
    translation_clients.add(websocket)

    try:
        await websocket.wait_closed()
    finally:
        translation_clients.discard(websocket)
        print("[translator websocket] UI client disconnected", flush=True)


async def translation_ws_server():
    try:
        async with websockets.serve(
            translation_handler,
            "0.0.0.0",
            TRANSLATION_PORT
        ):
            print(
                f"[translator websocket] Started on ws://0.0.0.0:{TRANSLATION_PORT}",
                flush=True
            )
            await asyncio.Future()
    except Exception as e:
        print(f"[translator websocket error] {e}", flush=True)


def start_translation_ws_thread():
    global translation_loop

    translation_loop = asyncio.new_event_loop()

    def run_loop():
        asyncio.set_event_loop(translation_loop)
        translation_loop.run_until_complete(translation_ws_server())

    thread = threading.Thread(target=run_loop, daemon=True)
    thread.start()


async def _broadcast_translation(text):
    if not translation_clients:
        print("[translator websocket] No UI clients connected yet", flush=True)
        return

    message = json.dumps({
        "type": "translation",
        "text": text
    })

    for client in list(translation_clients):
        try:
            await client.send(message)
            print(f"[translator websocket] Sent to UI: {text}", flush=True)
        except websockets.exceptions.ConnectionClosed:
            translation_clients.discard(client)


def send_translation_to_ui(text):
    if translation_loop is None:
        print("[translator websocket] Loop not ready", flush=True)
        return

    asyncio.run_coroutine_threadsafe(
        _broadcast_translation(text),
        translation_loop
    )


# Start websocket server immediately
start_translation_ws_thread()


# =========================
# Translation model
# =========================

MODEL_NAME = "Helsinki-NLP/opus-mt-tc-big-fi-en"

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"[translator] Loading {MODEL_NAME} on {device}", flush=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
model.eval()

print("[translator] Model loaded", flush=True)


# =========================
# Log parsing
# =========================

ansi_re = re.compile(r"\x1b\[[0-9;]*m")
sentence_re = re.compile(r"Sentence:\s*(.+)$")


def translate(text: str) -> str:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=120,
            num_beams=4,
            do_sample=False,
        )

    return tokenizer.decode(output[0], skip_special_tokens=True)


print("[translator] Ready. Waiting for Sentence lines...\n", flush=True)


for line in sys.stdin:
    line = ansi_re.sub("", line).strip()

    # Keep showing original STT logs
    print(line, flush=True)

    match = sentence_re.search(line)
    if not match:
        continue

    fi_text = match.group(1).strip()

    if not fi_text:
        continue

    try:
        print(f"[translator] FI Sentence detected: {fi_text}", flush=True)

        en_text = translate(fi_text)

        print(f"EN Sentence: {en_text}\n", flush=True)

        send_translation_to_ui(en_text)

    except Exception as e:
        print(f"[translator error] {e}", flush=True)