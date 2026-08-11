import re
import sys
import os
from pathlib import Path
import torch
import asyncio
import json
import urllib.request
import urllib.error
import threading
import websockets
import argparse
from collections import deque
from difflib import SequenceMatcher
from datetime import datetime
import time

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

# =========================
# Per-test timing log
# =========================

SCRIPT_PATH = Path(__file__).resolve()
TEST_RUNS_ROOT = SCRIPT_PATH.parent / "test_runs"
RUN_STARTED_AT = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_NAME = f"{RUN_STARTED_AT}_{SCRIPT_PATH.stem}_{REQUESTED_PROVIDER}_{TRANSLATION_MODE}"
RUN_DIR = TEST_RUNS_ROOT / RUN_NAME
RUN_EVENTS_PATH = RUN_DIR / "events.jsonl"
RUN_SUMMARY_PATH = RUN_DIR / "timing_summary.txt"
RUN_LOG_LOCK = threading.Lock()

timing_samples = []

# End-to-end first-visible latency.
# We listen to RealtimeSTT's existing data websocket for recording_start,
# so the preset RealtimeSTT server does NOT need to be modified.
STT_EVENT_WS = os.getenv("STT_EVENT_WS", "ws://127.0.0.1:8888")

vad_state_lock = threading.Lock()
current_vad_turn_id = 0
current_vad_start_perf = None
current_vad_start_wall = None
current_vad_waiting_for_first_visible = False
first_visible_samples = []


async def _vad_event_listener():
    global current_vad_turn_id
    global current_vad_start_perf
    global current_vad_start_wall
    global current_vad_waiting_for_first_visible

    while True:
        try:
            async with websockets.connect(
                STT_EVENT_WS,
                max_size=None,   # RealtimeSTT also broadcasts large transcription_start audio payloads
            ) as websocket:
                print(f"[timing] listening for VAD events on {STT_EVENT_WS}", flush=True)

                async for raw in websocket:
                    if not isinstance(raw, str):
                        continue

                    try:
                        message = json.loads(raw)
                    except Exception:
                        continue

                    event_type = str(message.get("type", "")).lower()

                    if event_type == "recording_start":
                        with vad_state_lock:
                            current_vad_turn_id += 1
                            current_vad_start_perf = time.perf_counter()
                            current_vad_start_wall = time.time()
                            current_vad_waiting_for_first_visible = True

                            turn_id = current_vad_turn_id
                            wall = current_vad_start_wall

                        append_timing_event(
                            "RECORDING_START",
                            turn_id=turn_id,
                            speech_start_wall=wall,
                        )

                        print(
                            f"[LATENCY] recording started turn={turn_id}",
                            flush=True,
                        )

        except Exception as exc:
            print(
                f"[timing] VAD listener waiting for RealtimeSTT: {exc}",
                flush=True,
            )
            await asyncio.sleep(1.0)


def _run_vad_listener():
    asyncio.run(_vad_event_listener())


def start_vad_listener_thread():
    thread = threading.Thread(
        target=_run_vad_listener,
        daemon=True,
        name="helsinki-vad-timing-listener",
    )
    thread.start()


def record_first_visible_if_needed(
    source_text: str,
    target_text: str,
    event_label: str,
):
    global current_vad_waiting_for_first_visible

    with vad_state_lock:
        if (
            not current_vad_waiting_for_first_visible
            or current_vad_start_perf is None
        ):
            return

        turn_id = current_vad_turn_id
        start_perf = current_vad_start_perf
        start_wall = current_vad_start_wall
        current_vad_waiting_for_first_visible = False

    first_visible_perf = time.perf_counter()
    first_visible_wall = time.time()
    latency = first_visible_perf - start_perf

    first_visible_samples.append(latency)

    append_timing_event(
        "FIRST_VISIBLE",
        turn_id=turn_id,
        event_label=event_label,
        source_text=source_text,
        target_text=target_text,
        speech_start_wall=start_wall,
        first_visible_wall=first_visible_wall,
        first_visible_latency_sec=round(latency, 4),
    )

    print(
        f"[LATENCY] first visible turn={turn_id} "
        f"latency={latency:.3f}s",
        flush=True,
    )

    update_timing_summary()


def init_timing_run():
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "script": str(SCRIPT_PATH),
        "provider": REQUESTED_PROVIDER,
        "mode": TRANSLATION_MODE,
        "measurement_note": (
            "translation_processing_sec measures translator processing after "
            "RealtimeSTT has emitted a source unit; source_to_ui_sec measures "
            "receipt of that source unit to UI emission. It does not include "
            "the unknown amount of speech-to-RealtimeSTT stabilization delay."
        ),
    }

    append_timing_event("RUN_START", **metadata)
    print(f"[timing] run folder: {RUN_DIR}", flush=True)


def append_timing_event(event_type: str, **fields):
    event = {
        "ts": datetime.now().isoformat(timespec="milliseconds"),
        "event": event_type,
        **fields,
    }

    with RUN_LOG_LOCK:
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        with RUN_EVENTS_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")


def update_timing_summary():
    if not timing_samples:
        return

    translation_times = [
        x["translation_processing_sec"]
        for x in timing_samples
        if x.get("translation_processing_sec") is not None
    ]

    source_to_ui_times = [
        x["source_to_ui_sec"]
        for x in timing_samples
        if x.get("source_to_ui_sec") is not None
    ]

    def stats(values):
        if not values:
            return None

        ordered = sorted(values)
        n = len(ordered)

        def percentile(p):
            if n == 1:
                return ordered[0]
            position = (n - 1) * p
            lo = int(position)
            hi = min(lo + 1, n - 1)
            fraction = position - lo
            return ordered[lo] * (1 - fraction) + ordered[hi] * fraction

        return {
            "count": n,
            "average": sum(ordered) / n,
            "median": percentile(0.50),
            "p90": percentile(0.90),
            "max": max(ordered),
            "min": min(ordered),
        }

    translation_stats = stats(translation_times)
    source_to_ui_stats = stats(source_to_ui_times)
    first_visible_stats = stats(first_visible_samples)

    lines = [
        f"Run: {RUN_NAME}",
        f"Provider: {REQUESTED_PROVIDER}",
        f"Mode: {TRANSLATION_MODE}",
        "",
        "IMPORTANT:",
        "These timings start when rt_translate_from_logs.py receives a source unit.",
        "They do not include RealtimeSTT's earlier speech-recognition/stabilization delay.",
        "",
    ]

    if translation_stats:
        lines += [
            "Translation processing:",
            f"  count:   {translation_stats['count']}",
            f"  average: {translation_stats['average']:.3f} s",
            f"  median:  {translation_stats['median']:.3f} s",
            f"  p90:     {translation_stats['p90']:.3f} s",
            f"  min:     {translation_stats['min']:.3f} s",
            f"  max:     {translation_stats['max']:.3f} s",
            "",
        ]

    if source_to_ui_stats:
        lines += [
            "Source-unit received -> UI emission:",
            f"  count:   {source_to_ui_stats['count']}",
            f"  average: {source_to_ui_stats['average']:.3f} s",
            f"  median:  {source_to_ui_stats['median']:.3f} s",
            f"  p90:     {source_to_ui_stats['p90']:.3f} s",
            f"  min:     {source_to_ui_stats['min']:.3f} s",
            f"  max:     {source_to_ui_stats['max']:.3f} s",
            "",
        ]

    if first_visible_stats:
        lines += [
            "RealtimeSTT recording start -> first visible subtitle:",
            f"  count:   {first_visible_stats['count']}",
            f"  average: {first_visible_stats['average']:.3f} s",
            f"  median:  {first_visible_stats['median']:.3f} s",
            f"  p90:     {first_visible_stats['p90']:.3f} s",
            f"  min:     {first_visible_stats['min']:.3f} s",
            f"  max:     {first_visible_stats['max']:.3f} s",
        ]

    RUN_SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def now_wall() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def diag(stage: str, **data) -> None:
    parts = [f"[DIAG {stage}]", f"t={now_wall()}"]

    for key, value in data.items():
        parts.append(f"{key}={value}")

    print(" ".join(parts), flush=True)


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
MAX_SUBTITLE_SECONDS = 3.2
SUBTITLE_GAP_SECONDS = 0.05

# Live subtitles should not build a long backlog.
# When a newer translation arrives, old waiting chunks are usually already stale.
CLEAR_PENDING_SUBTITLES_ON_NEW_TRANSLATION = True
MAX_SUBTITLE_CHUNKS_PER_TRANSLATION = 3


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

async def _clear_pending_subtitle_chunks() -> int:
    """Remove subtitle chunks that are waiting but not currently displayed."""
    if subtitle_queue is None:
        return 0

    removed = 0

    while True:
        try:
            subtitle_queue.get_nowait()
            subtitle_queue.task_done()
            removed += 1
        except asyncio.QueueEmpty:
            break

    return removed


async def _enqueue_subtitles(text):
    if subtitle_queue is None:
        print("[subtitle] Queue not ready", flush=True)
        return

    chunks = build_subtitle_chunks(text)

    if MAX_SUBTITLE_CHUNKS_PER_TRANSLATION:
        chunks = chunks[:MAX_SUBTITLE_CHUNKS_PER_TRANSLATION]

    removed = 0
    if CLEAR_PENDING_SUBTITLES_ON_NEW_TRANSLATION:
        removed = await _clear_pending_subtitle_chunks()

    for chunk in chunks:
        await subtitle_queue.put(chunk)

    if removed:
        print(
            f"[subtitle] Dropped {removed} stale pending chunk(s)",
            flush=True,
        )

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
        "Previous subtitles for context only.",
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



# =========================
# Stable sentence memory decision
# =========================
# We still wait for the existing 3.5s sentence stability logic.
# Right before sending a stable sentence to subtitles, Qwen checks whether
# that sentence's meaning was already translated. If yes, skip. If the new
# sentence contains a meaningful correction/addition, translate it.

TRANSLATED_SENTENCE_MEMORY_MAX = int(get_env("TRANSLATED_SENTENCE_MEMORY_MAX", "20"))
translated_sentence_memory = deque(maxlen=TRANSLATED_SENTENCE_MEMORY_MAX)


def clean_model_json_output(text: str) -> str:
    text = text or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = text.strip()

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text).strip()

    return text


def parse_json_object_from_model(text: str) -> dict:
    text = clean_model_json_output(text)

    try:
        return json.loads(text)
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")

    if start >= 0 and end > start:
        return json.loads(text[start:end + 1])

    raise ValueError(f"No JSON object found in model output: {text[:300]}")


def remember_translated_sentence(source_text: str, target_text: str, memory_note: str = "") -> None:
    source_text = clean_text(source_text)
    target_text = clean_text(target_text)
    memory_note = clean_text(memory_note)

    if not source_text or not target_text:
        return

    translated_sentence_memory.append({
        "source": source_text,
        "translation": target_text,
        "note": memory_note or target_text,
    })


def qwen_translate_or_skip_with_memory(source_text: str) -> dict:
    model_name = REQUESTED_MODEL or get_env("QWEN_MODEL", "qwen3.6:27b")
    base_url = get_env("OLLAMA_BASE_URL", get_env("QWEN_BASE_URL", "http://localhost:11434"))
    url = base_url.rstrip("/") + "/api/chat"

    recent_memory = list(translated_sentence_memory)[-TRANSLATED_SENTENCE_MEMORY_MAX:]
    context = build_ai_context()

    system_prompt = f"""
You are a real-time lecture subtitle translator with duplicate-memory control.

Source language: {SOURCE_LANGUAGE_NAME}
Target language: {TARGET_LANGUAGE_NAME}

You receive ONE stable source sentence that has already waited 3.5 seconds.
You also receive recent translated sentence memory.

Rules:
- If the current source sentence has already been translated with the same meaning, return action "skip".
- If the current source sentence is only a small ASR wording correction and the old subtitle still preserves the meaning, return action "skip".
- If the current source sentence corrects an important previous mistake, such as a name, number, negation, technical term, or changed meaning, return action "translate" with the corrected subtitle.
- If the current source sentence repeats old meaning but adds a new idea at the end, return action "translate" and translate only the new added idea if possible.
- If it is a new sentence/idea, return action "translate".
- Keep subtitle English short, natural, and close to the speaker.
- Preserve names, technical terms, numbers, and units.
- Correct obvious ASR mistakes only when the intended meaning is clear.
- Return JSON only.

JSON format:
{{
  "action": "translate" or "skip",
  "translation": "English subtitle if action is translate, otherwise empty string",
  "memory_note": "short stable meaning note",
  "reason": "short reason"
}}
""".strip()

    user_prompt = f"""
RECENT TRANSLATED SENTENCE MEMORY:
{json.dumps(recent_memory, ensure_ascii=False)}

ROLLING CONTEXT ONLY, DO NOT TRANSLATE:
{context}

CURRENT STABLE SOURCE SENTENCE TO PROCESS:
{source_text}

Return JSON only.
""".strip()

    options = {
        "temperature": float(get_env("MEMORY_DECISION_TEMPERATURE", "0.0")),
        "top_p": 0.9,
        "num_predict": int(get_env("MEMORY_DECISION_NUM_PREDICT", "180")),
        "num_ctx": int(get_env("QWEN_NUM_CTX", "8192")),
    }

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "think": False,
        "keep_alive": get_env("QWEN_KEEP_ALIVE", "30m"),
        "options": options,
    }

    diag(
        "memory_decision_request_start",
        model=model_name,
        source_chars=len(source_text),
        memory_items=len(recent_memory),
    )

    request_start = time.monotonic()

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        raw_response = response.read().decode("utf-8", errors="replace")

    elapsed = time.monotonic() - request_start
    data = json.loads(raw_response)
    output = (data.get("message") or {}).get("content", "")

    diag(
        "memory_decision_response_done",
        elapsed=f"{elapsed:.2f}s",
        output_chars=len(output),
    )

    parsed = parse_json_object_from_model(output)

    action = clean_text(str(parsed.get("action", "translate"))).lower()
    translation = clean_text(str(parsed.get("translation", "")))
    memory_note = clean_text(str(parsed.get("memory_note", "")))
    reason = clean_text(str(parsed.get("reason", "")))

    if action not in ["translate", "skip"]:
        action = "translate"

    return {
        "action": action,
        "translation": translation,
        "memory_note": memory_note,
        "reason": reason,
    }


def translate_or_skip_with_memory(source_text: str) -> dict:
    # Keep Helsinki/OpenAI simple; memory decision is tuned for local Qwen/Ollama.
    if ACTIVE_PROVIDER != "qwen":
        target = translate(source_text)
        return {
            "action": "translate",
            "translation": target,
            "memory_note": target,
            "reason": "non_qwen_provider",
        }

    try:
        decision = qwen_translate_or_skip_with_memory(source_text)

        if decision["action"] == "translate" and not decision.get("translation"):
            decision["translation"] = translate(source_text)
            decision["reason"] = decision.get("reason", "") + " fallback_empty_translation"

        return decision

    except Exception as e:
        diag("memory_decision_failed", error=repr(e).replace(" ", "_"))
        target = translate(source_text)
        return {
            "action": "translate",
            "translation": target,
            "memory_note": target,
            "reason": "memory_decision_failed_fallback",
        }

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

# RealtimeSTT partial lines look like:
# [13:47:20.681] Finnish text here
# Sometimes several timestamped partials appear on one physical line.
partial_re = re.compile(
    r"\[(\d{2}:\d{2}:\d{2}\.\d{3})\]\s*([^\[]+)"
)


# =========================
# Partial STT active-buffer tracking logic
# =========================

# Why this section exists:
# RealtimeSTT final Sentence: only appears after pauses, so we use completed
# sentence-like units from partial text for lower latency. The dangerous part is
# that partial text is a growing/revising ASR buffer. A sentence that appears in
# a later bigger partial may contain content we already translated earlier.
#
# This version does NOT use global "text seen before => skip forever" logic.
# Instead it keeps an ordered committed prefix for the current ASR buffer:
# - already translated source units are considered the front of the current buffer
# - new partial/final text is fuzzy-trimmed against that committed prefix
# - only the remaining tail is considered for translation
#
# This allows intentional repetition:
#   "A. A. A."
# After translating first "A.", the prefix trimmer removes only the first A.
# The second and third A still appear in the remaining tail and are translated.

FORCE_SEND_CHARS = 220
MIN_FINAL_REMAINDER_CHARS = 12

PENDING_SOURCE_HISTORY = 80
MIN_PENDING_STABLE_COUNT = 3
MIN_PENDING_AGE_SECONDS = 0.70
MIN_STABLE_SENTENCE_CHARS = 32

# Fuzzy prefix trimming. Lower is more aggressive, higher is safer but may repeat.
COMMITTED_PREFIX_SIMILARITY = 0.78
COMMITTED_PREFIX_MIN_WORDS = 3
COMMITTED_COVERED_SIMILARITY = 0.86

# Pending candidate matching.
PENDING_MATCH_SIMILARITY = 0.82
PENDING_STRONG_SIMILARITY = 0.92

last_partial_send_time = time.monotonic()

# Ordered source units already sent for the current active RealtimeSTT buffer.
# This is intentionally reset after the official final Sentence: for that buffer.
committed_source_units = []

# Stable candidates waiting to be safe enough for partial translation.
pending_source_units = deque(maxlen=PENDING_SOURCE_HISTORY)


def debug_print_sent_source_history(reason: str, new_units=None) -> None:
    """Print which ordered source units Python currently considers committed."""
    new_units = new_units or []

    print(f"[sent-source] {reason}", flush=True)

    if new_units:
        for index, unit in enumerate(new_units, start=1):
            print(f"[sent-source] NEW {index}: {unit}", flush=True)
    else:
        print("[sent-source] NEW: none", flush=True)

    if not committed_source_units:
        print("[sent-source] COMMITTED: empty", flush=True)
        return

    print(
        f"[sent-source] COMMITTED count={len(committed_source_units)}",
        flush=True,
    )

    for index, unit in enumerate(committed_source_units, start=1):
        print(f"[sent-source] COMMITTED {index}: {unit}", flush=True)


def normalize_for_compare(text: str) -> str:
    text = clean_text(text).lower()
    text = re.sub(r"[^\wåäöÅÄÖ]+", " ", text, flags=re.UNICODE)
    return clean_text(text)


def text_similarity(a: str, b: str) -> float:
    a_norm = normalize_for_compare(a)
    b_norm = normalize_for_compare(b)

    if not a_norm or not b_norm:
        return 0.0

    return SequenceMatcher(None, a_norm, b_norm).ratio()


def word_count(text: str) -> int:
    normalized = normalize_for_compare(text)
    if not normalized:
        return 0
    return len(normalized.split())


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


def extract_complete_source_units(text: str):
    """
    Extract completed source sentence units.

    Rules:
    - . ? ! are sentence endings.
    - ... is live hesitation/incomplete speech, not a sentence ending.
    """
    text = clean_text(text)

    if not text:
        return []

    units = []
    start = 0
    i = 0

    while i < len(text):
        char = text[i]
        is_sentence_end = False

        if char in ["?", "!"]:
            is_sentence_end = True

        elif char == ".":
            previous_is_dot = i > 0 and text[i - 1] == "."
            next_is_dot = i + 1 < len(text) and text[i + 1] == "."

            if not previous_is_dot and not next_is_dot:
                is_sentence_end = True

        if is_sentence_end:
            end = i + 1
            unit = clean_text(text[start:end])

            if unit:
                units.append(unit)

            start = end

            while start < len(text) and text[start].isspace():
                start += 1

            i = start
            continue

        i += 1

    return units


def looks_like_incomplete_finnish(chunk_text: str) -> bool:
    text = clean_text(chunk_text)

    if not text:
        return True

    lower_raw = text.lower().strip()
    lower = lower_raw.rstrip(" ,.;:—-")

    weak_endings = [
        "että",
        "kun",
        "niin",
        "mutta",
        "koska",
        "eli",
        "ja",
        "tai",
        "sekä",
        "sitten",
        "siitä",
        "tästä",
        "on hyvä",
        "on hyvää",
        "täytyy",
        "pystyy",
        "voidaan",
        "saadaan",
        "tarkoittaa",
        "riippuu",
        "johtuu",
        "me tehtiin näitä",
        "missä me tehtiin näitä",
    ]

    if lower.endswith(tuple(weak_endings)):
        return True

    if lower_raw.endswith((".", "?", "!")):
        return False

    return True


def is_too_short_for_partial(source_unit: str) -> bool:
    source_unit = clean_text(source_unit)

    if len(source_unit) >= MIN_STABLE_SENTENCE_CHARS:
        return False

    if source_unit.endswith("?") and word_count(source_unit) >= 4:
        return False

    return True


def committed_source_text() -> str:
    return clean_text(" ".join(committed_source_units))


def find_word_boundary_cuts(text: str):
    cuts = set()

    for match in re.finditer(r"[\s,;:]+", text):
        cuts.add(match.end())

    for match in re.finditer(r"[.!?…]+", text):
        cuts.add(match.end())

    return sorted(cuts)


def find_best_committed_prefix_cut(text: str):
    """
    Find where the already-translated committed prefix ends in the current ASR
    buffer. Returns a character cut position, or None if no safe cut exists.

    This is the core anti-repeat rule. It removes only the already-translated
    front of the growing ASR buffer, so later intentional repeats still survive.
    """
    text = clean_text(text)
    committed = committed_source_text()

    if not text or not committed:
        return None

    committed_norm = normalize_for_compare(committed)
    text_norm = normalize_for_compare(text)

    if not committed_norm or not text_norm:
        return None

    committed_words = committed_norm.split()
    text_words = text_norm.split()

    # Current text is only a rollback/repeat of already committed content.
    # No new tail exists yet.
    if len(text_words) <= len(committed_words):
        score = text_similarity(text, committed)
        if score >= COMMITTED_COVERED_SIMILARITY or committed_norm.startswith(text_norm):
            return len(text)

    best_cut = None
    best_score = 0.0
    committed_len = len(committed_norm)

    # Search at word/sentence boundaries only, so we never cut in the middle
    # of a source word.
    for cut in find_word_boundary_cuts(text):
        prefix = clean_text(text[:cut])
        remainder = clean_text(text[cut:].lstrip(" ,.;:—-"))

        if not prefix:
            continue

        prefix_norm = normalize_for_compare(prefix)
        if not prefix_norm:
            continue

        prefix_words = prefix_norm.split()

        if len(prefix_words) < COMMITTED_PREFIX_MIN_WORDS:
            continue

        # Do not test cuts that are absurdly far from the committed prefix size.
        # Some tolerance is needed because ASR may rewrite "koneennäkö" as
        # "koneen näkö" or add discourse words like "kun/niin".
        length_ratio = len(prefix_norm) / max(1, committed_len)
        if length_ratio < 0.45 or length_ratio > 1.45:
            continue

        score = text_similarity(prefix, committed)

        # Prefer cuts that leave a meaningful tail. But allow full cut when
        # the current partial is fully covered by committed content.
        if not remainder and score < COMMITTED_COVERED_SIMILARITY:
            continue

        if score > best_score:
            best_score = score
            best_cut = cut

    if best_cut is not None and best_score >= COMMITTED_PREFIX_SIMILARITY:
        return best_cut

    return None


def trim_committed_prefix(text: str) -> str:
    """
    Remove the already-translated front of the current ASR buffer.

    Example:
      committed: "A."
      current:   "A. A."
      result:    "A."

    That means real repeated speech is preserved if it appears at a new later
    position in the buffer.
    """
    text = clean_text(text)

    if not text:
        return ""

    cut = find_best_committed_prefix_cut(text)

    if cut is None:
        return text

    remainder = clean_text(text[cut:].lstrip(" ,.;:—-"))

    if remainder:
        print(
            f"[source-trim] removed committed prefix, remaining tail: {remainder}",
            flush=True,
        )
    else:
        print(
            "[source-trim] current text is already covered by committed prefix",
            flush=True,
        )

    return remainder


def find_pending_candidate(source_unit: str):
    source_unit = clean_text(source_unit)

    if not source_unit:
        return None

    best_candidate = None
    best_score = 0.0

    for candidate in pending_source_units:
        old_text = clean_text(candidate.get("text", ""))

        if not old_text:
            continue

        old_norm = normalize_for_compare(old_text)
        new_norm = normalize_for_compare(source_unit)

        if not old_norm or not new_norm:
            continue

        if old_norm == new_norm:
            return candidate

        if new_norm.startswith(old_norm) or old_norm.startswith(new_norm):
            return candidate

        score = text_similarity(old_text, source_unit)

        if score > best_score:
            best_score = score
            best_candidate = candidate

    if best_score >= PENDING_MATCH_SIMILARITY:
        return best_candidate

    return None


def update_pending_source_unit(source_unit: str):
    source_unit = clean_text(source_unit)

    if not source_unit:
        return None

    now = time.monotonic()
    candidate = find_pending_candidate(source_unit)

    if candidate is None:
        candidate = {
            "text": source_unit,
            "stable_count": 1,
            "first_seen": now,
            "last_seen": now,
        }
        pending_source_units.append(candidate)
        return candidate

    old_text = clean_text(candidate.get("text", ""))
    score = text_similarity(old_text, source_unit)
    old_norm = normalize_for_compare(old_text)
    new_norm = normalize_for_compare(source_unit)

    if old_norm == new_norm or score >= PENDING_STRONG_SIMILARITY:
        candidate["stable_count"] = int(candidate.get("stable_count", 1)) + 1

        if len(source_unit) >= len(old_text):
            candidate["text"] = source_unit

    elif new_norm.startswith(old_norm):
        # Meaning extended, so wait for it to stabilize again.
        candidate["text"] = source_unit
        candidate["stable_count"] = 1

    elif old_norm.startswith(new_norm):
        # Temporary ASR rollback; keep the longer candidate.
        candidate["stable_count"] = max(1, int(candidate.get("stable_count", 1)))

    else:
        candidate["text"] = source_unit
        candidate["stable_count"] = 1

    candidate["last_seen"] = now
    return candidate


def pending_candidate_is_ready(candidate) -> bool:
    if not candidate:
        return False

    text = clean_text(candidate.get("text", ""))

    if not text:
        return False

    if looks_like_incomplete_finnish(text):
        return False

    if is_too_short_for_partial(text):
        return False

    stable_count = int(candidate.get("stable_count", 1))
    age = time.monotonic() - float(candidate.get("first_seen", time.monotonic()))

    return stable_count >= MIN_PENDING_STABLE_COUNT and age >= MIN_PENDING_AGE_SECONDS


def remove_pending_units_matching(source_text: str) -> None:
    source_units = extract_complete_source_units(source_text)

    if not source_units:
        source_units = [clean_text(source_text)]

    keep = []

    for candidate in pending_source_units:
        candidate_text = clean_text(candidate.get("text", ""))

        if not candidate_text:
            continue

        matched = False

        for source_unit in source_units:
            source_unit = clean_text(source_unit)

            if not source_unit:
                continue

            score = text_similarity(candidate_text, source_unit)
            length_ratio = min(len(candidate_text), len(source_unit)) / max(len(candidate_text), len(source_unit))

            if candidate_text == source_unit or (length_ratio >= 0.72 and score >= 0.90):
                matched = True
                break

        if not matched:
            keep.append(candidate)

    pending_source_units.clear()
    pending_source_units.extend(keep)


def build_new_partial_sentence_chunk(partial_text: str) -> str:
    """
    Build a source chunk from the uncommitted tail of the current partial.

    This is where intentional repetition is protected:
    - We first trim only the already-translated prefix.
    - If the speaker repeats a sentence after that prefix, it remains in the tail.
    """
    tail_text = trim_committed_prefix(partial_text)

    if not tail_text:
        return ""

    source_units = extract_complete_source_units(tail_text)

    if not source_units:
        return ""

    ready_units = []

    for source_unit in source_units:
        source_unit = clean_text(source_unit)

        if not source_unit:
            continue

        candidate = update_pending_source_unit(source_unit)

        if not pending_candidate_is_ready(candidate):
            continue

        candidate_text = clean_text(candidate.get("text", ""))

        if not candidate_text:
            continue

        if candidate_text in ready_units:
            continue

        ready_units.append(candidate_text)

        combined = clean_text(" ".join(ready_units))

        if len(combined) >= FORCE_SEND_CHARS:
            break

        # Keep Qwen calls small enough for readable subtitles.
        if len(ready_units) >= 2:
            break

    return clean_text(" ".join(ready_units))


def mark_source_units_translated(source_text: str, reason: str = "translated source unit") -> None:
    source_text = clean_text(source_text)

    if not source_text:
        return

    units = extract_complete_source_units(source_text)

    if not units:
        units = [source_text]

    newly_marked_units = []

    for unit in units:
        unit = clean_text(unit)

        if not unit:
            continue

        committed_source_units.append(unit)
        newly_marked_units.append(unit)

    remove_pending_units_matching(source_text)
    debug_print_sent_source_history(reason, newly_marked_units)


def mark_partial_sent(source_text: str) -> None:
    global last_partial_send_time

    last_partial_send_time = time.monotonic()
    mark_source_units_translated(
        source_text,
        reason="marked after Partial subtitle was sent",
    )


def build_final_remainder_text(source_text: str) -> str:
    """
    For final Sentence: lines, translate only the uncommitted tail.

    If partial subtitles already covered the front of the final sentence, this
    removes that front. If the final sentence contains an intentional repeated
    sentence later in the text, that repeated sentence stays in the tail.
    """
    source_text = clean_text(source_text)

    if not source_text:
        return ""

    tail_text = trim_committed_prefix(source_text)

    if not tail_text:
        return ""

    units = extract_complete_source_units(tail_text)

    if not units:
        units = [tail_text]

    # Avoid translating tiny broken tails created by ASR punctuation changes.
    final_units = []
    for unit in units:
        unit = clean_text(unit)
        if not unit:
            continue
        if word_count(unit) < 2 and len(unit) < MIN_FINAL_REMAINDER_CHARS:
            continue
        final_units.append(unit)

    return clean_text(" ".join(final_units))


def reset_partial_force_state() -> None:
    global last_partial_send_time

    last_partial_send_time = time.monotonic()
    print("[sent-source] RESET active source buffer after final Sentence", flush=True)
    committed_source_units.clear()
    pending_source_units.clear()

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



def translate_and_emit(
    source_text: str,
    event_label: str = "Sentence",
    source_received_perf: float | None = None,
) -> bool:
    source_text = clean_text(source_text)

    if not source_text:
        return False

    print(
        f"[translator] {SOURCE_LABEL} {event_label} detected: {source_text}",
        flush=True,
    )

    if source_received_perf is None:
        source_received_perf = time.perf_counter()

    translation_started_perf = time.perf_counter()
    decision = translate_or_skip_with_memory(source_text)
    translation_finished_perf = time.perf_counter()

    translation_processing_sec = (
        translation_finished_perf - translation_started_perf
    )

    action = decision.get("action", "translate")
    target_text = clean_text(decision.get("translation", ""))
    memory_note = clean_text(decision.get("memory_note", ""))
    reason = clean_text(decision.get("reason", ""))

    diag(
        "memory_decision",
        action=action,
        reason=reason.replace(" ", "_")[:120],
        source_chars=len(source_text),
        target_chars=len(target_text),
    )

    if action == "skip":
        print(
            f"[memory-skip] Already covered; not sending subtitle: {source_text}",
            flush=True,
        )

        append_timing_event(
            "TRANSLATION_SKIPPED",
            event_label=event_label,
            source_text=source_text,
            translation_processing_sec=round(translation_processing_sec, 4),
            reason=reason,
        )
        return False

    if not target_text:
        print(
            f"[memory-skip] Empty translation after decision; not sending subtitle: {source_text}",
            flush=True,
        )
        return False

    if ACTIVE_PROVIDER != "helsinki":
        remember_ai_turn(source_text, target_text)

    remember_translated_sentence(source_text, target_text, memory_note=memory_note)

    print(f"{TARGET_LABEL} {event_label}: {target_text}\n", flush=True)

    # Old message type: keeps previous translation/history UI working
    send_translation_to_ui(target_text)

    # Send both original and translated text to UI
    send_bilinguala_to_ui(source_text, target_text)

    # Readable timed subtitles for live display
    send_subtitles_to_ui(target_text)

    ui_emitted_perf = time.perf_counter()
    source_to_ui_sec = ui_emitted_perf - source_received_perf

    # This is the end-to-end Helsinki pipeline measurement:
    # RealtimeSTT recording start -> first committed translation sent to UI.
    record_first_visible_if_needed(
        source_text=source_text,
        target_text=target_text,
        event_label=event_label,
    )

    timing_item = {
        "event_label": event_label,
        "source_text": source_text,
        "target_text": target_text,
        "translation_processing_sec": translation_processing_sec,
        "source_to_ui_sec": source_to_ui_sec,
    }
    timing_samples.append(timing_item)

    append_timing_event(
        "TRANSLATION_EMITTED",
        event_label=event_label,
        source_text=source_text,
        target_text=target_text,
        translation_processing_sec=round(translation_processing_sec, 4),
        source_to_ui_sec=round(source_to_ui_sec, 4),
        provider=ACTIVE_PROVIDER,
    )

    update_timing_summary()

    print(
        f"[TIMING] translate={translation_processing_sec:.3f}s "
        f"source->ui={source_to_ui_sec:.3f}s",
        flush=True,
    )

    return True

init_timing_run()
start_vad_listener_thread()

print(
    "[translator] Ready. Waiting for final Sentence lines and stable realtime sentence units...\n",
    flush=True,
)


for line in sys.stdin:
    source_line_received_perf = time.perf_counter()
    line = ansi_re.sub("", line).strip()

    # Keep showing original STT logs
    print(line, flush=True)

    # =========================
    # 1. Handle realtime partial STT lines
    # =========================

    if "Sentence:" not in line:
        partial_time, partial_text = extract_latest_partial(line)

        if partial_text:
            print(
                f"[partial debug] {partial_time}: {partial_text}",
                flush=True,
            )

            force_chunk = build_new_partial_sentence_chunk(partial_text)

            if not force_chunk:
                print(
                    "[force-send] waiting for new completed sentence",
                    flush=True,
                )
                continue

            try:
                print(
                    f"[force-send] translating completed sentence unit: {force_chunk}",
                    flush=True,
                )

                did_translate = translate_and_emit(
                    force_chunk,
                    event_label="Partial",
                    source_received_perf=source_line_received_perf,
                )

                if did_translate:
                    mark_partial_sent(force_chunk)

            except Exception as e:
                print(f"[force-send error] {e}", flush=True)

        continue

    # =========================
    # 2. Handle final Sentence lines
    # =========================

    match = sentence_re.search(line)

    if not match:
        continue

    source_text = clean_text(match.group(1))

    if not source_text:
        continue

    try:
        text_to_translate = build_final_remainder_text(source_text)

        if not text_to_translate:
            print(
                "[translator] Final Sentence received, but it is already "
                "covered by partial subtitles. Skipping duplicate.",
                flush=True,
            )
            debug_print_sent_source_history(
                "Final Sentence skipped because these source unit(s) were already sent",
            )
            reset_partial_force_state()
            continue

        if text_to_translate != source_text:
            print(
                f"[translator] Final Sentence trimmed to new sentence unit(s): "
                f"{text_to_translate}",
                flush=True,
            )
            event_label = "Final remainder"
        else:
            event_label = "Sentence"

        did_translate = translate_and_emit(
            text_to_translate,
            
            event_label=event_label,
        )

        if did_translate:
            mark_source_units_translated(
                text_to_translate,
                reason=f"marked after {event_label} subtitle was sent",
            )

        reset_partial_force_state()

    except Exception as e:
        print(f"[translator error] {e}", flush=True)
        reset_partial_force_state()
