import re
import sys
import torch
import asyncio
import json
import threading
import websockets
import argparse
from collections import deque 

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from llm_translation_provider import (
    translate_with_llm,
    LLMTranslationError,
    get_env,
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--mode",
    choices=["fi-en", "en-fi"],
    default="fi-en",
    help="Translation direction: fi-en or en-fi",
)

parser.add_argument(
    "--provider",
    choices=["auto", "helsinki", "openai", "qwen"],
    default="auto",
    help="Translation provider: auto, helsinki, openai, or qwen",
)

parser.add_argument(
    "--model",
    default=None,
    help="Optional model override. If empty, provider-specific default from .env is used.",
)

parser.add_argument(
    "--no-ui",
    action="store_true",
    help="Disable websocket/subtitle UI server. Useful for command-line tests.",
)

args, _ = parser.parse_known_args()

TRANSLATION_MODE = args.mode
REQUESTED_PROVIDER = args.provider
REQUESTED_MODEL = args.model
ENABLE_UI = not args.no_ui


def resolve_runtime_provider(requested_provider: str) -> str:
    if requested_provider == "helsinki":
        return "helsinki"

    if requested_provider in ["openai", "qwen"]:
        return requested_provider

    if get_env("QWEN_BASE_URL"):
        return "qwen"

    if get_env("OPENAI_API_KEY"):
        return "openai"

    return "helsinki"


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

ABBREVIATIONS = [
    "i.e.",
    "e.g.",
    "etc.",
    "vs.",
    "Mr.",
    "Mrs.",
    "Ms.",
    "Dr.",
    "Prof.",
    "U.S.",
    "U.K.",
]


def protect_abbreviations(text: str):
    replacements = {}

    for abbr in ABBREVIATIONS:
        pattern = re.compile(re.escape(abbr), re.IGNORECASE)

        while True:
            match = pattern.search(text)
            if not match:
                break

            token = f"__ABBR_{len(replacements)}__"
            replacements[token] = match.group(0)

            text = text[:match.start()] + token + text[match.end():]

    return text, replacements


def restore_abbreviations(text: str, replacements: dict) -> str:
    for token, original in replacements.items():
        text = text.replace(token, original)

    return text


def split_into_sentence_parts(text: str):
    text = clean_text(text)

    protected_text, replacements = protect_abbreviations(text)

    # Split only after real sentence-ending punctuation.
    parts = re.split(r"(?<=[.!?…])\s+", protected_text)

    restored_parts = []

    for part in parts:
        part = restore_abbreviations(part, replacements)
        part = clean_text(part)

        if part:
            restored_parts.append(part)

    return restored_parts


def find_best_split_index(text: str, limit: int = SCREEN_MAX) -> int:
    search_text = text[:limit + 1]
    min_good_split = int(limit * 0.45)

    candidates = []

    # 1. Prefer commas and phrase punctuation.
    for i in range(min_good_split, len(search_text)):
        if search_text[i] in [",", ";", ":", "—", "-"]:
            candidates.append(i + 1)

    if candidates:
        return candidates[-1]

    # 2. Prefer connector words.
    connector_re = re.compile(
        r"\s(and|but|because|so|which|when|if|that|while|although|however|then)\s",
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


def build_subtitle_chunks(translated_text: str):
    # This uses the exact same translated text as the latest translation box.
    sentence_parts = split_into_sentence_parts(translated_text)

    chunks = []

    for sentence in sentence_parts:
        if len(sentence) <= SCREEN_MAX:
            chunks.append(wrap_to_two_lines(sentence))
        else:
            for chunk in split_long_sentence(sentence):
                chunks.append(wrap_to_two_lines(chunk))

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
    if not ENABLE_UI:
        return

    if translation_loop is None:
        print("[subtitle] Loop not ready", flush=True)
        return

    asyncio.run_coroutine_threadsafe(
        _enqueue_subtitles(text),
        translation_loop
    )

def send_translation_to_ui(text):
    if not ENABLE_UI:
        return

    if translation_loop is None:
        print("[translator websocket] Loop not ready", flush=True)
        return

    asyncio.run_coroutine_threadsafe(
        _broadcast_translation(text),
        translation_loop
    )

def send_bilinguala_to_ui(source_text: str, target_text: str):
    if not ENABLE_UI:
        return

    if translation_loop is None:
        print("[translator websocket] Loop not ready", flush=True)
        return
    
    if TRANSLATION_MODE == "fi-en":
        payload = {
            "type": "bilingual",
            "source": "fi",
            "fi": source_text,
            "en": target_text,
        }

    else:
        payload = {
            "type": "bilingual",
            "source": "en",
            "fi": target_text,
            "en": source_text,
        }

    asyncio.run_coroutine_threadsafe(
        _broadcast_message(payload),
        translation_loop
    )

# Start websocket server unless disabled for CLI tests.
if ENABLE_UI:
    start_translation_ws_thread()
else:
    print("[translator websocket] UI disabled for this run", flush=True)


# =========================
# Translation model
# =========================

FI_TO_EN_MODEL = "Helsinki-NLP/opus-mt-tc-big-fi-en"
EN_TO_FI_MODEL = "Helsinki-NLP/opus-mt-en-fi"


device = "cuda" if torch.cuda.is_available() else "cpu"

MODE_CONFIG = {
    "fi-en": {
        "source_lang": "fi",
        "target_lang": "en",
        "source_label": "FI",
        "target_label": "EN",
        "source_language_name": "Finnish",
        "target_language_name": "English",
        "model_name": FI_TO_EN_MODEL,
    },
    "en-fi": {
        "source_lang": "en",
        "target_lang": "fi",
        "source_label": "EN",
        "target_label": "FI",
        "source_language_name": "English",
        "target_language_name": "Finnish",
        "model_name": EN_TO_FI_MODEL,
    },
}

mode_config = MODE_CONFIG[TRANSLATION_MODE]

MODEL_NAME = mode_config["model_name"]
SOURCE_LABEL = mode_config["source_label"]
TARGET_LABEL = mode_config["target_label"]
SOURCE_LANGUAGE_NAME = mode_config["source_language_name"]
TARGET_LANGUAGE_NAME = mode_config["target_language_name"]
ACTIVE_PROVIDER = resolve_runtime_provider(REQUESTED_PROVIDER)
AI_CONTEXT_MAX_TURNS= 7
ai_context_turns = deque(maxlen=AI_CONTEXT_MAX_TURNS)

def build_ai_context() -> str:
    if not ai_context_turns:
        return ""
    
    lines = [
        "Previous finalized subtitles for context only.",
        "Do not translate these again.",
        "",
    ]

    for index, turn in enumerate (ai_context_turns, start=1):
        lines.append(f"{index}. {SOURCE_LABEL}: {turn['source']}")
        lines.append(f"   {TARGET_LABEL}: {turn['target']}")

    return "\n".join(lines)

def remember_ai_turn(source_text: str, target_text: str) -> None:
    source_text = clean_text(source_text)
    target_text = clean_text(target_text)

    if not source_text or not target_text:
        return 
    
    ai_context_turns.append({
        "source": source_text,
        "target": target_text,
    })

print(
    f"[translator] Mode: {TRANSLATION_MODE} "
    f"{SOURCE_LABEL} -> {TARGET_LABEL}",
    flush=True,
)

print(
    f"[translator] Requested provider: {REQUESTED_PROVIDER}, "
    f"active provider: {ACTIVE_PROVIDER}, "
    f"model override: {REQUESTED_MODEL}",
    flush=True,
)

print(f"[translator] Loading {MODEL_NAME} on {device}", flush=True)

tokenizer=AutoTokenizer.from_pretrained(MODEL_NAME)
model=AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
model.eval()

# =========================
# Log parsing
# =========================

ansi_re = re.compile(r"\x1b\[[0-9;]*m")
sentence_re = re.compile(r"Sentence:\s*(.+)$")


def translate_with_helsinki(text: str) -> str:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=120,
            num_beams=4,
            do_sample=False,
        )

    return tokenizer.decode(output[0], skip_special_tokens=True)


def translate(text: str) -> str:
    if ACTIVE_PROVIDER == "helsinki":
        return translate_with_helsinki(text)

    context = build_ai_context()

    try:
        return translate_with_llm(
            text=text,
            provider=ACTIVE_PROVIDER,
            source_language=SOURCE_LANGUAGE_NAME,
            target_language=TARGET_LANGUAGE_NAME,
            model=REQUESTED_MODEL,
            context=context,
        )

    except LLMTranslationError as e:
        print(
            f"[translator fallback] LLM provider error: {e}. "
            f"Falling back to Helsinki-NLP.",
            flush=True,
        )
        return translate_with_helsinki(text)

    except Exception as e:
        print(
            f"[translator fallback] Unexpected {ACTIVE_PROVIDER} error: {e}. "
            f"Falling back to Helsinki-NLP.",
            flush=True,
        )
        return translate_with_helsinki(text)


print("[translator] Ready. Waiting for Sentence lines...\n", flush=True)


for line in sys.stdin:
    line = ansi_re.sub("", line).strip()

    # Keep showing original STT logs
    print(line, flush=True)

    match = sentence_re.search(line)
    if not match:
        continue

    source_text=match.group(1).strip()

    if not source_text:
        continue
    try:
        print(
            f"[translator] {SOURCE_LABEL} Sentence detected: {source_text}", flush=True
        )

        target_text = translate(source_text)

        if ACTIVE_PROVIDER != "helsinki":
            remember_ai_turn(source_text, target_text)

        print(f"{TARGET_LABEL} Sentence: {target_text}\n", flush=True)

        # Old message type: keeps previous translation/history UI working
        send_translation_to_ui(target_text)

        # Send both original and translated text to UI
        send_bilinguala_to_ui(source_text, target_text)

        # Readable timed subtitles for live display
        send_subtitles_to_ui(target_text)

    except Exception as e:
        print(f"[translator error] {e}", flush=True)