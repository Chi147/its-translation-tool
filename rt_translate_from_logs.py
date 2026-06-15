import re
import sys
import torch
import asyncio
import json
import threading
import queue
import websockets
import argparse
import time
from collections import deque
from datetime import datetime
import itertools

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

MIN_SUBTITLE_SECONDS = 0.85
MAX_SUBTITLE_SECONDS = 2.40
SUBTITLE_GAP_SECONDS = 0.03

# IMPORTANT:
# The subtitle queue must not decide to drop accepted text.
# Repetition is controlled upstream by sending each completed source sentence once.
MAX_SUBTITLE_CHUNKS_PER_TRANSLATION = None

diag_job_counter = itertools.count(1)


def now_wall() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def diag(stage: str, **data) -> None:
    parts = [f"[DIAG {stage}]", f"t={now_wall()}"]
    for key, value in data.items():
        parts.append(f"{key}={value}")
    print(" ".join(parts), flush=True)

def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def estimate_subtitle_duration(text: str, queue_size: int = 0) -> float:
    chars = len(text.replace("\n", " "))

    # Live subtitles need to drain the FIFO queue quickly enough to stay near real time.
    if queue_size <= 1:
        cps = 18
    elif queue_size <= 3:
        cps = 22
    else:
        cps = 26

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

    # Split translated subtitles after sentence-ending punctuation.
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

    # 1. Prefer commas and phrase punctuation for display wrapping only.
    # This does NOT define when source sentences are sent for translation.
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
        if len(sentence) <= SCREEN_MAX:
            chunks.append(wrap_to_two_lines(sentence))
        else:
            for chunk in split_long_sentence(sentence):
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
        item = await subtitle_queue.get()

        if isinstance(item, dict):
            subtitle_text = item["text"]
            enqueued_at = item.get("enqueued_at")
            chunk_index = item.get("chunk_index")
            chunk_total = item.get("chunk_total")
            original_text_chars = item.get("original_text_chars")
        else:
            # Backward compatibility if old string chunks are still in queue.
            subtitle_text = item
            enqueued_at = None
            chunk_index = None
            chunk_total = None
            original_text_chars = None

        queue_size = subtitle_queue.qsize()

        duration = estimate_subtitle_duration(
            subtitle_text,
            queue_size=queue_size
        )

        display_wait = None

        if enqueued_at is not None:
            display_wait = time.monotonic() - enqueued_at

        diag(
            "subtitle_show",
            wait=f"{display_wait:.2f}s" if display_wait is not None else "?",
            duration=f"{duration:.2f}s",
            queue_size=queue_size,
            chunk=f"{chunk_index}/{chunk_total}" if chunk_index is not None else "?",
            chars=len(subtitle_text),
            original_text_chars=original_text_chars if original_text_chars is not None else "?",
            text=subtitle_text.replace(chr(10), "_/_").replace(" ", "_")[:120],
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

    if MAX_SUBTITLE_CHUNKS_PER_TRANSLATION is not None:
        chunks = chunks[:MAX_SUBTITLE_CHUNKS_PER_TRANSLATION]

    queue_before = subtitle_queue.qsize()
    enqueue_time = time.monotonic()

    diag(
        "subtitle_enqueue_start",
        chunks=len(chunks),
        queue_before=queue_before,
        text_chars=len(text),
    )

    for chunk_index, chunk in enumerate(chunks, start=1):
        await subtitle_queue.put({
            "text": chunk,
            "enqueued_at": enqueue_time,
            "chunk_index": chunk_index,
            "chunk_total": len(chunks),
            "original_text_chars": len(text),
        })

    queue_after = subtitle_queue.qsize()

    diag(
        "subtitle_enqueue_done",
        chunks=len(chunks),
        queue_before=queue_before,
        queue_after=queue_after,
    )

    print(
        f"[subtitle] Queued {len(chunks)} subtitle chunk(s); "
        f"queue size is now {subtitle_queue.qsize()}",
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

AI_CONTEXT_MAX_TURNS = 8
ai_context_turns = deque(maxlen=AI_CONTEXT_MAX_TURNS)


def build_ai_context(current_source_context: str = "") -> str:
    """Return only a small rolling context to keep Qwen fast."""
    if not ai_context_turns:
        return ""

    lines = ["Context only; do not translate:"]

    for turn in ai_context_turns:
        lines.append(f"{SOURCE_LABEL}: {turn['source']}")
        lines.append(f"{TARGET_LABEL}: {turn['target']}")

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

print(f"[translator] Loading fallback model {MODEL_NAME} on {device}", flush=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
model.eval()


# =========================
# Log parsing
# =========================

ansi_re = re.compile(r"\x1b\[[0-9;]*m")
sentence_re = re.compile(r"Sentence:\s*(.+)$")

# RealtimeSTT partial lines look like:
# [13:47:20.681] Finnish text here
# Sometimes several timestamped partials appear on one physical line.
partial_re = re.compile(
    r"\[(\d{2}:\d{2}:\d{2}\.\d{3})\]\s*([^\[]+)"
)


# =========================
# Punctuation sentence tracking with real 3-second stability timer
# =========================

# Strategy:
# 1. Read cumulative partial text from RealtimeSTT.
# 2. Extract completed source sentences ending in a real . ? !
# 3. Do NOT trust a sentence immediately when punctuation first appears.
# 4. Keep each sentence pending until that sentence text has stayed unchanged
#    for PENDING_SENTENCE_STABILITY_SECONDS.
# 5. If the official final "Sentence:" line arrives before the wait finishes,
#    flush the remaining unsent sentence(s) from the final corrected text.
#
# Commas, semicolons, colons, dashes, etc. are NOT sentence boundaries.
# "..." is treated as unfinished speech and does NOT count as a completed sentence.

PENDING_SENTENCE_STABILITY_SECONDS = float(get_env("SENTENCE_STABILITY_SECONDS", "3.5"))

# How many source sentences from the current RealtimeSTT buffer have already
# been translated and sent to the UI.
committed_sentence_count = 0

# Pending completed source sentences from the current RealtimeSTT buffer.
# Index in this list = sentence position inside the current ASR buffer.
# Each item:
#   {
#     "text": latest sentence text,
#     "stable_since": monotonic time when this exact sentence text appeared,
#     "last_seen": monotonic time when it was last observed,
#   }
pending_source_sentences = []

# The old implementation only checked the 3-second stability window when a new
# STT log line arrived. This made it look like translation waited for the final
# Sentence line. These objects let a background timer wake up independently.
sentence_state_lock = threading.RLock()
translation_job_queue = queue.Queue()
latest_partial_context = ""



def extract_latest_partial(line: str):
    matches = list(partial_re.finditer(line))

    if not matches:
        return None, None

    match = matches[-1]
    partial_time = match.group(1)
    partial_text = match.group(2)

    partial_text = re.sub(r"\s*&&&.*$", "", partial_text)

    noise_markers = [
        "Data client disconnected",
        "Control client disconnected",
        "[translator websocket]",
        "[translator]",
        "[subtitle]",
        "Traceback",
        "ERROR:",
    ]

    for marker in noise_markers:
        if marker in partial_text:
            partial_text = partial_text.split(marker, 1)[0]

    partial_text = clean_text(partial_text)

    if not partial_text:
        return None, None

    return partial_time, partial_text


def is_real_sentence_ending(text: str, index: int) -> bool:
    char = text[index]

    if char in ["?", "!"]:
        return True

    if char != ".":
        return False

    # Treat "..." as incomplete live speech, not as a finished sentence.
    previous_is_dot = index > 0 and text[index - 1] == "."
    next_is_dot = index + 1 < len(text) and text[index + 1] == "."

    if previous_is_dot or next_is_dot:
        return False

    return True


def extract_complete_source_sentences(text: str):
    """
    Extract source sentences that end with . ? !

    Only full sentence endings count.
    Mid-sentence punctuation such as comma, semicolon, colon, dash, etc.
    is ignored so the sentence can continue changing.
    """
    text = clean_text(text)

    if not text:
        return []

    sentences = []
    start = 0
    i = 0

    while i < len(text):
        if is_real_sentence_ending(text, i):
            end = i + 1
            sentence = clean_text(text[start:end])

            if sentence:
                sentences.append(sentence)

            start = end

            while start < len(text) and text[start].isspace():
                start += 1

            i = start
            continue

        i += 1

    return sentences


def _same_sentence_text(a: str, b: str) -> bool:
    """Whitespace-insensitive exact match. Any real ASR text change resets the stability timer."""
    return clean_text(a) == clean_text(b)


def update_pending_source_sentences(partial_text: str) -> None:
    """
    Update pending sentence slots from the latest cumulative partial buffer.

    If a completed sentence at a given position changes, its 5-second timer
    restarts. This is the key fix for cases like:
      early: "Kuva on aina."
      later: "Kuva on aina oikeastaan numeerinen esitys ..."
    """
    global pending_source_sentences

    now = time.monotonic()
    completed_sentences = extract_complete_source_sentences(partial_text)

    # If ASR rolls back and reports fewer completed sentences, discard pending
    # slots that no longer exist. Already committed slots stay counted; final
    # Sentence will reset the whole state at the buffer boundary.
    if len(pending_source_sentences) > len(completed_sentences):
        pending_source_sentences = pending_source_sentences[:len(completed_sentences)]

    for index, sentence in enumerate(completed_sentences):
        sentence = clean_text(sentence)
        if not sentence:
            continue

        if index >= len(pending_source_sentences):
            pending_source_sentences.append({
                "text": sentence,
                "stable_since": now,
                "last_seen": now,
            })

            diag(
                "sentence_first_seen",
                index=index + 1,
                chars=len(sentence),
                text=sentence[:120].replace(" ", "_"),
            )

            print(
                f"[sentence-tracker] pending sentence {index + 1} first seen; "
                f"waiting {PENDING_SENTENCE_STABILITY_SECONDS:.1f}s: {sentence}",
                flush=True,
            )
            continue

        candidate = pending_source_sentences[index]
        old_text = clean_text(candidate.get("text", ""))

        if _same_sentence_text(old_text, sentence):
            candidate["last_seen"] = now
        else:
            candidate["text"] = sentence
            candidate["stable_since"] = now
            candidate["last_seen"] = now

            diag(
                "sentence_changed",
                index=index + 1,
                chars=len(sentence),
                text=sentence[:120].replace(" ", "_"),
            )

            print(
                f"[sentence-tracker] pending sentence {index + 1} changed; "
                f"resetting 5s timer: {sentence}",
                flush=True,
            )


def get_ready_stable_partial_sentences():
    """
    Return pending sentences that have stayed unchanged for at least 5 seconds.

    We only return from committed_sentence_count forward, in order, so subtitle
    order remains natural. A later sentence will not jump ahead of an earlier
    unsent sentence.
    """
    now = time.monotonic()
    ready_sentences = []

    index = committed_sentence_count

    while index < len(pending_source_sentences):
        candidate = pending_source_sentences[index]
        sentence = clean_text(candidate.get("text", ""))
        stable_since = float(candidate.get("stable_since", now))
        age = now - stable_since

        if not sentence:
            break

        if age < PENDING_SENTENCE_STABILITY_SECONDS:
            remaining = PENDING_SENTENCE_STABILITY_SECONDS - age
            print(
                f"[sentence-tracker] sentence {index + 1} not stable long enough; "
                f"wait {remaining:.1f}s more: {sentence}",
                flush=True,
            )
            break

        ready_sentences.append(sentence)
        index += 1

    return ready_sentences


def get_final_unsent_sentences(final_text: str):
    """
    Final Sentence lines are not translated as one big paragraph.
    They are only used to flush remaining sentence-by-sentence content that
    was not already sent from stable partials.
    """
    completed_sentences = extract_complete_source_sentences(final_text)

    if not completed_sentences:
        return []

    if len(completed_sentences) <= committed_sentence_count:
        return []

    return completed_sentences[committed_sentence_count:]


def mark_completed_sentence_sent() -> None:
    global committed_sentence_count

    committed_sentence_count += 1
    print(
        f"[sentence-tracker] committed source sentence count = {committed_sentence_count}",
        flush=True,
    )


def reset_sentence_tracking_state(reason: str = "final Sentence boundary") -> None:
    global committed_sentence_count, pending_source_sentences

    print(
        f"[sentence-tracker] RESET from {committed_sentence_count} to 0 "
        f"after {reason}",
        flush=True,
    )
    committed_sentence_count = 0
    pending_source_sentences = []


def set_latest_partial_context(partial_text: str) -> None:
    global latest_partial_context

    with sentence_state_lock:
        latest_partial_context = clean_text(partial_text)


def reserve_ready_stable_sentences():
    """
    Reserve stable pending sentences for translation.

    Reservation increments committed_sentence_count immediately, before Qwen
    runs, so the final Sentence line cannot enqueue the same sentence again.
    """
    global committed_sentence_count

    jobs = []
    now = time.monotonic()

    with sentence_state_lock:
        while committed_sentence_count < len(pending_source_sentences):
            index = committed_sentence_count
            candidate = pending_source_sentences[index]
            sentence = clean_text(candidate.get("text", ""))
            stable_since = float(candidate.get("stable_since", now))
            age = now - stable_since

            if not sentence:
                break

            if age < PENDING_SENTENCE_STABILITY_SECONDS:
                break

            committed_sentence_count += 1
            job_id = next(diag_job_counter)
            reserved_at = time.monotonic()

            jobs.append({
                "job_id": job_id,
                "source_text": sentence,
                "event_label": "Stable partial sentence",
                "current_source_context": latest_partial_context,
                "reserved_at": reserved_at,
                "stable_age": age,
            })

            diag(
                "sentence_reserved",
                job=job_id,
                stable_age=f"{age:.2f}s",
                chars=len(sentence),
                text=sentence[:120].replace(" ", "_"),
            )

            print(
                f"[sentence-timer] reserved sentence {committed_sentence_count} "
                f"after {age:.1f}s stable: {sentence}",
                flush=True,
            )

    return jobs


def reserve_final_unsent_sentences(final_text: str):
    """
    Reserve only final sentences that were not already reserved/sent by the
    timer. The final line is not translated as one big paragraph.
    """
    global committed_sentence_count, pending_source_sentences, latest_partial_context

    jobs = []
    final_text = clean_text(final_text)
    completed_sentences = extract_complete_source_sentences(final_text)

    with sentence_state_lock:
        start_index = committed_sentence_count

        for sentence in completed_sentences[start_index:]:
            sentence = clean_text(sentence)
            if not sentence:
                continue

            committed_sentence_count += 1

            job_id = next(diag_job_counter)
            reserved_at = time.monotonic()

            jobs.append({
                "job_id": job_id,
                "source_text": sentence,
                "event_label": "Final unsent sentence",
                "current_source_context": final_text,
                "reserved_at": reserved_at,
                "stable_age": "final",
            })

            diag(
                "final_sentence_reserved",
                job=job_id,
                index=committed_sentence_count,
                chars=len(sentence),
                text=sentence[:120].replace(" ", "_"),
            )

            print(
                f"[sentence-final] reserved final unsent sentence "
                f"{committed_sentence_count}: {sentence}",
                flush=True,
            )

        print(
            f"[sentence-tracker] RESET from {committed_sentence_count} to 0 "
            "after final Sentence line",
            flush=True,
        )
        committed_sentence_count = 0
        pending_source_sentences = []
        latest_partial_context = ""

    return jobs


def stability_timer_loop():
    """Wake up independently of STT logs and enqueue stable sentences."""
    print(
        f"[sentence-timer] Started. Stability window: "
        f"{PENDING_SENTENCE_STABILITY_SECONDS:.1f}s",
        flush=True,
    )

    while True:
        time.sleep(0.2)

        try:
            jobs = reserve_ready_stable_sentences()
            for job in jobs:
                translation_job_queue.put(job)
        except Exception as e:
            print(f"[sentence-timer error] {e}", flush=True)



# =========================
# Translation
# =========================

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


def translate(text: str, current_source_context: str = "") -> str:
    if ACTIVE_PROVIDER == "helsinki":
        return translate_with_helsinki(text)

    context = build_ai_context(current_source_context=current_source_context)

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


def translate_and_emit(
    source_text: str,
    event_label: str = "Partial sentence",
    current_source_context: str = "",
) -> bool:
    source_text = clean_text(source_text)

    if not source_text:
        return False

    print(
        f"[translator] {SOURCE_LABEL} {event_label} detected: {source_text}",
        flush=True,
    )

    target_text = translate(source_text, current_source_context=current_source_context)

    if ACTIVE_PROVIDER != "helsinki":
        remember_ai_turn(source_text, target_text)

    print(f"{TARGET_LABEL} {event_label}: {target_text}\n", flush=True)

    # Old message type: keeps previous translation/history UI working.
    send_translation_to_ui(target_text)

    # Send both original and translated text to UI.
    send_bilinguala_to_ui(source_text, target_text)

    # Readable timed subtitles for live display.
    send_subtitles_to_ui(target_text)

    return True


def translation_worker_loop():
    print("[translation-worker] Started", flush=True)

    while True:
        job = translation_job_queue.get()

        try:
            source_text = job.get("source_text", "")
            event_label = job.get("event_label", "Partial sentence")
            current_source_context = job.get("current_source_context", "")

            print(
                f"[translation-worker] translating queued job: {source_text}",
                flush=True,
            )

            job_id = job.get("job_id", "?")
            reserved_at = job.get("reserved_at")
            worker_start = time.monotonic()

            queue_wait = None
            if reserved_at:
                queue_wait = worker_start - reserved_at

            diag(
                "translation_worker_start",
                job=job_id,
                queue_wait=f"{queue_wait:.2f}s" if queue_wait is not None else "?",
                translation_queue_size=translation_job_queue.qsize(),
                chars=len(source_text),
            )

            translate_and_emit(
                source_text,
                event_label=event_label,
                current_source_context=current_source_context,
            )

            worker_end = time.monotonic()

            diag(
                "translation_worker_done",
                job=job_id,
                worker_total=f"{worker_end - worker_start:.2f}s",
            )

        except Exception as e:
            print(f"[translation-worker error] {e}", flush=True)

        finally:
            translation_job_queue.task_done()


def start_background_translation_threads():
    threading.Thread(target=translation_worker_loop, daemon=True).start()
    threading.Thread(target=stability_timer_loop, daemon=True).start()


start_background_translation_threads()


print(
    "[translator] Ready. Translating completed sentences after real stability timer. "
    "Final Sentence lines flush only unsent sentences.\n",
    flush=True,
)


for line in sys.stdin:
    line = ansi_re.sub("", line).strip()

    # Keep showing original STT logs.
    print(line, flush=True)

    # =========================
    # 1. Handle realtime partial STT lines
    # =========================

    if "Sentence:" not in line:
        partial_time, partial_text = extract_latest_partial(line)

        if not partial_text:
            continue

        print(
            f"[partial debug] {partial_time}: {partial_text}",
            flush=True,
        )

        diag(
            "partial_received",
            stt_time=partial_time,
            chars=len(partial_text),
            text=partial_text[:120].replace(" ","_")
        )

        # Update pending sentence slots. The background timer will send a
        # sentence once it has been unchanged for SENTENCE_STABILITY_SECONDS.
        with sentence_state_lock:
            latest_partial_context = partial_text
            update_pending_source_sentences(partial_text)

        continue

    # =========================
    # 2. Handle final Sentence lines
    # =========================

    match = sentence_re.search(line)

    if not match:
        continue

    source_text = clean_text(match.group(1))

    print(
        f"[translator] Final {SOURCE_LABEL} Sentence received. "
        "Queueing only unsent completed sentence(s): "
        f"{source_text}",
        flush=True,
    )

    final_jobs = reserve_final_unsent_sentences(source_text)

    if not final_jobs:
        print(
            "[sentence-final] Final Sentence had no unsent completed sentences.",
            flush=True,
        )

    for job in final_jobs:
        translation_job_queue.put(job)
