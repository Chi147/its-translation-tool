import re
import sys
import torch
import asyncio
import json
import threading
import websockets

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# =========================
# Subtitle display logic
# =========================

CPL_MAX = 42
SCREEN_MAX = CPL_MAX * 2

TARGET_CPS = 24
FAST_CPS = 30

MIN_SUBTITLE_SECONDS = 1.0
MAX_SUBTITLE_SECONDS = 3.0
SUBTITLE_GAP_SECONDS = 0.05


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def estimate_subtitle_duration(text: str, queue_size: int = 0) -> float:
    chars = len(text.replace("\n", " "))

    if queue_size <= 2:
        cps = 20
    elif queue_size <= 5:
        cps = 25
    else:
        cps = 30

    duration = chars / cps

    return max(
        MIN_SUBTITLE_SECONDS,
        min(MAX_SUBTITLE_SECONDS, duration)
    )


def split_into_sentence_parts(text: str):
    text = clean_text(text)

    # Split by strong sentence endings, but keep punctuation.
    parts = re.findall(r"[^.!?…]+[.!?…]+[\"')\]]?|[^.!?…]+$", text)

    return [clean_text(part) for part in parts if clean_text(part)]


def find_best_split_index(text: str, limit: int = SCREEN_MAX) -> int:
    search_text = text[:limit + 1]
    min_good_split = int(limit * 0.45)

    candidates = []

    # 1. Prefer punctuation / phrase boundaries.
    for i in range(min_good_split, len(search_text)):
        if search_text[i] in [",", ";", ":", "—"]:
            candidates.append(i + 1)

    if candidates:
        return candidates[-1]

    # 2. Prefer connector words.
    connector_re = re.compile(
        r"\s(but|because|so|and|which|when|if|that|while|although|however)\s",
        re.IGNORECASE,
    )

    for match in connector_re.finditer(search_text):
        if match.start() >= min_good_split:
            candidates.append(match.start())

    if candidates:
        return candidates[-1]

    # 3. Split at nearest space.
    space_index = search_text.rfind(" ")

    if space_index > 0:
        return space_index

    # 4. Emergency split.
    return limit


def split_long_sentence(sentence: str):
    remaining = clean_text(sentence)
    chunks = []

    while len(remaining) > SCREEN_MAX:
        split_index = find_best_split_index(remaining, SCREEN_MAX)

        chunk = clean_text(remaining[:split_index])
        if chunk:
            chunks.append(chunk)

        remaining = clean_text(remaining[split_index:])

    if remaining:
        chunks.append(remaining)

    return chunks


def wrap_to_two_lines(chunk: str) -> str:
    text = clean_text(chunk)

    if len(text) <= CPL_MAX:
        return text

    best_index = -1
    best_score = float("inf")

    for i, char in enumerate(text):
        if char != " ":
            continue

        first_len = len(text[:i])
        second_len = len(text[i + 1:])

        if first_len <= CPL_MAX and second_len <= CPL_MAX:
            score = abs(first_len - second_len)

            if score < best_score:
                best_score = score
                best_index = i

    if best_index != -1:
        return text[:best_index] + "\n" + text[best_index + 1:]

    fallback_index = text.rfind(" ", 0, CPL_MAX)

    if fallback_index > 0:
        return text[:fallback_index] + "\n" + text[fallback_index + 1:]

    return text


def build_subtitle_chunks(translated_text: str):
    sentence_parts = split_into_sentence_parts(translated_text)

    chunks = []

    for sentence in sentence_parts:
        long_chunks = split_long_sentence(sentence)

        for chunk in long_chunks:
            chunks.append(wrap_to_two_lines(chunk))

    return chunks

# =========================
# Translation WebSocket
# =========================

TRANSLATION_PORT = 8899

translation_clients = set()
translation_loop = None
subtitle_queue = None


async def translation_handler(websocket):
    print("[translator websocket] UI client connected", flush=True)
    translation_clients.add(websocket)

    try:
        await websocket.wait_closed()
    finally:
        translation_clients.discard(websocket)
        print("[translator websocket] UI client disconnected", flush=True)


async def translation_ws_server():
    global subtitle_queue

    try:
        subtitle_queue = asyncio.Queue()
        asyncio.create_task(subtitle_player())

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


async def _broadcast_message(payload):
    if not translation_clients:
        print("[translator websocket] No UI clients connected yet", flush=True)
        return

    message = json.dumps(payload)

    for client in list(translation_clients):
        try:
            await client.send(message)
        except websockets.exceptions.ConnectionClosed:
            translation_clients.discard(client)


async def _broadcast_translation(text):
    await _broadcast_message({
        "type": "translation",
        "text": text
    })

async def subtitle_player():
    global subtitle_queue

    print("[subtitle] Subtitle player started", flush=True)

    while True:
        subtitle_text = await subtitle_queue.get()

        queue_size = subtitle_queue.qsize()

        duration = estimate_subtitle_duration(
            subtitle_text,
            queue_size=queue_size
        )

        await _broadcast_message({
            "type": "subtitle",
            "text": subtitle_text,
            "duration": duration
        })

        print(
            f"[subtitle] Showing for {duration:.2f}s: "
            f"{subtitle_text.replace(chr(10), ' / ')}",
            flush=True
        )

        await asyncio.sleep(duration)

        # Clear subtitle before showing the next one.
        await _broadcast_message({
            "type": "subtitle",
            "text": "",
            "clear": True
        })

        await asyncio.sleep(SUBTITLE_GAP_SECONDS)

        subtitle_queue.task_done()

async def _enqueue_subtitles(text):
    if subtitle_queue is None:
        print("[subtitle] Queue not ready", flush=True)
        return

    chunks = build_subtitle_chunks(text)

    for chunk in chunks:
        await subtitle_queue.put(chunk)

    print(
        f"[subtitle] Queued {len(chunks)} subtitle chunk(s)",
        flush=True
    )


def send_subtitles_to_ui(text):
    if translation_loop is None:
        print("[subtitle] Loop not ready", flush=True)
        return

    asyncio.run_coroutine_threadsafe(
        _enqueue_subtitles(text),
        translation_loop
    )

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

        # Full translation for debug/history
        send_translation_to_ui(en_text)

        # Readable timed subtitles for live display
        send_subtitles_to_ui(en_text)

    except Exception as e:
        print(f"[translator error] {e}", flush=True)