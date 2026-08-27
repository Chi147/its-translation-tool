import os
import wave
import csv
import zipfile
import atexit
from openai import OpenAI
from pydantic import BaseModel, Field

import time
import re
from pathlib import Path
from datetime import datetime
import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps
import json
import urllib.request
import asyncio
import threading
import queue
import websockets
from collections import deque
from scipy.signal import resample

#global

BROWSER_DATA_PORT = 8888
BROWSER_CONTROL_PORT = 6006

audio_lock = threading.Lock()
audio_chunks = deque()
total_samples_seen = 0

translation_request_queue = queue.Queue(maxsize=1)
translation_result_queue = queue.Queue()
translation_busy_lock = threading.Lock()
translation_busy = False
translation_request_id = 0

glossary_request_queue = queue.Queue(maxsize=1)
glossary_result_queue = queue.Queue()
glossary_busy_lock = threading.Lock()
glossary_busy = False

# Prepared domain glossaries.
# These are file-based glossaries loaded from ./glossaries/*.json.
ENABLE_DOMAIN_GLOSSARIES = False
DOMAIN_GLOSSARY_MAX_ACTIVE = 3
DOMAIN_GLOSSARY_MAX_TERMS_PER_GLOSSARY = 16
DOMAIN_GLOSSARY_MIN_SCORE = 4
DOMAIN_GLOSSARY_RECENT_FI_CHARS = 1400


MODEL_NAME = "large-v3"
TRANSLATION_MODE = os.getenv("TRANSLATION_MODE", "fi-en").strip().lower()
if TRANSLATION_MODE not in {"fi-en", "en-fi"}:
    raise ValueError(f"Unsupported TRANSLATION_MODE: {TRANSLATION_MODE}")

SOURCE_LANGUAGE, TARGET_LANGUAGE = TRANSLATION_MODE.split("-")
LANGUAGE = SOURCE_LANGUAGE

LANGUAGE_NAMES = {"fi": "Finnish", "en": "English"}
SOURCE_LANGUAGE_NAME = LANGUAGE_NAMES[SOURCE_LANGUAGE]
TARGET_LANGUAGE_NAME = LANGUAGE_NAMES[TARGET_LANGUAGE]


# Runtime language switching: keep Whisper/translator loaded and change only mode state.
mode_lock = threading.RLock()
MODE_GENERATION = 0

def get_mode_generation() -> int:
    with mode_lock:
        return MODE_GENERATION

def set_translation_mode(mode: str) -> dict:
    global TRANSLATION_MODE, SOURCE_LANGUAGE, TARGET_LANGUAGE, LANGUAGE
    global SOURCE_LANGUAGE_NAME, TARGET_LANGUAGE_NAME, MODE_GENERATION
    global total_samples_seen

    mode = str(mode or "").strip().lower()
    if mode not in {"fi-en", "en-fi"}:
        raise ValueError(f"Unsupported TRANSLATION_MODE: {mode}")

    with mode_lock:
        if mode == TRANSLATION_MODE:
            return {
                "type": "mode_changed",
                "mode": TRANSLATION_MODE,
                "source_language": SOURCE_LANGUAGE,
                "target_language": TARGET_LANGUAGE,
                "generation": MODE_GENERATION,
                "changed": False,
            }

        TRANSLATION_MODE = mode
        SOURCE_LANGUAGE, TARGET_LANGUAGE = mode.split("-")
        LANGUAGE = SOURCE_LANGUAGE
        SOURCE_LANGUAGE_NAME = LANGUAGE_NAMES[SOURCE_LANGUAGE]
        TARGET_LANGUAGE_NAME = LANGUAGE_NAMES[TARGET_LANGUAGE]
        MODE_GENERATION += 1
        generation = MODE_GENERATION

    # Drop buffered audio from the previous direction. The model stays loaded.
    with audio_lock:
        audio_chunks.clear()
        total_samples_seen = 0

    # Remove queued work from the previous direction. An already-running model
    # request cannot be cancelled, but its result is discarded by generation.
    for q in (translation_request_queue, translation_result_queue):
        try:
            while True:
                q.get_nowait()
        except queue.Empty:
            pass

    set_translation_busy(False)

    print(
        f"[MODE_SWITCH] {SOURCE_LANGUAGE_NAME} → {TARGET_LANGUAGE_NAME} "
        f"(generation={generation}, model kept loaded)",
        flush=True,
    )

    return {
        "type": "mode_changed",
        "mode": TRANSLATION_MODE,
        "source_language": SOURCE_LANGUAGE,
        "target_language": TARGET_LANGUAGE,
        "generation": generation,
        "changed": True,
    }


STEP_SEC = 0.25          # realtime mode: ask Whisper often
WINDOW_SEC = 5.0        # shorter window for lower latency
SAFETY_DELAY = 0.9     # realtime mode: lower stability delay

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")
OPENAI_TIMEOUT_SEC = 10.0

openai_client = OpenAI(
    timeout=OPENAI_TIMEOUT_SEC,
    max_retries=1,
)


class TranslationResponse(BaseModel):
    translation: str = Field(
        description="Natural target-language translation of the entire growing source utterance"
    )

OLLAMA_URL = "http://localhost:11434/api/chat"
QWEN_MODEL = "qwen3.6:27b"
MAX_CONTEXT_PAIRS = 4

SUBTITLE_MAX_CHARS = 84

# Term memory is disabled for this test. Keep the helpers, but do not ask
# Qwen to return terms while TERM_OUTPUT_MAX is 0.
TERM_MEMORY_MAX = 8
TERM_OUTPUT_MAX = 0

# Sentence-buffered translation. Faster-Whisper still commits stable words
# incrementally, but Qwen receives one complete punctuation-bounded sentence.
QWEN_MAX_SENTENCE_WORDS = 80
QWEN_MAX_SILENCE_FLUSH_WORDS = 48

# Growing-source / immediate common-prefix experiment.
# As soon as matching translations share a prefix, expose the full common prefix.
# A source sentence ending in a period is finalized with ONE GPT request and its
# complete translation is flushed immediately. It does not need a second
# translation comparison and does not retry on a final-prefix conflict.
# No safety-tail subtraction and no minimum increment threshold.
RETRANSLATE_AFTER_NEW_WORDS = 4
MIN_RETRANSLATE_INTERVAL_SEC = 1.5
STABILITY_HISTORY = 2
SAFETY_TAIL_WORDS = 0
MIN_VISIBLE_COMMIT_WORDS = 0
BOUNDARY_CONFIRM_SILENCE_SEC = 0.70
MAX_FINAL_PREFIX_RETRIES = 1

# Keep growing subtitles smooth: non-final stable commits expose at most
# this many NEW lexical words at once. Final flushes are not capped.
MAX_VISIBLE_WORDS_PER_COMMIT = 6

# These are different concepts:
# - CONSUME_LOOKAHEAD_WORDS protects against consuming unstable ASR tails.
# - QWEN_LOOKAHEAD_WORDS is extra Finnish context shown to Qwen, but not translated.
CONSUME_LOOKAHEAD_WORDS = 1
QWEN_LOOKAHEAD_WORDS = 0

RECENT_AUDIO_SEC = 0.75

# =========================
# Secondary speech validation (Silero VAD)
# =========================
# RMS is still the cheap first-stage gate. Silero only runs when RMS says
# there may be speech. It checks a short recent window and does NOT trim or
# modify the 5 s audio window that Whisper receives.
SILERO_CHECK_SEC = 1.0
SILERO_VAD_THRESHOLD = 0.50
SILERO_MIN_SPEECH_DURATION_MS = 100
SILERO_MIN_TOTAL_SPEECH_MS = 120
SILERO_MIN_SILENCE_DURATION_MS = 100
SILERO_SPEECH_PAD_MS = 0

# Reject a Whisper segment only when BOTH of these indicate no reliable speech.
# These mirror Whisper/faster-whisper's usual conservative no-speech logic.
ASR_NO_SPEECH_PROB_THRESHOLD = 0.60
ASR_LOW_LOGPROB_THRESHOLD = -1.00

# Known silence-hallucination phrases get one extra guard: if Silero found only
# a tiny amount of speech-like audio, do not commit them.
KNOWN_HALLUCINATION_MIN_SPEECH_MS = 250

# =========================
# Adaptive audio activity gate
# =========================
# This gate decides when it is worth asking Whisper to process the current
# rolling window. It does NOT modify, denoise, trim, or VAD-filter the audio.
# Whisper still receives the original audio_window unchanged.
NOISE_FRAME_MS = 50
NOISE_PERCENTILE = 20

# Background-noise tracking.
# Falling noise levels are learned relatively quickly.
# Rising levels are learned slowly, especially while speech is active, so
# the speaker's voice does not get absorbed into the estimated noise floor.
NOISE_SMOOTH_DOWN = 0.25
NOISE_SMOOTH_UP_IDLE = 0.08
NOISE_SMOOTH_UP_SPEECH = 0.01

# Initial automatic sensitivity.
# Start requires a clearer rise above background.
# Continue is deliberately easier so quiet syllables/endings are preserved.
SPEECH_START_NOISE_RATIO = 1.40
SPEECH_CONTINUE_NOISE_RATIO = 1.20

# Absolute safety floors for extremely quiet inputs.
MIN_SPEECH_START_RMS = 0.0045
MIN_SPEECH_CONTINUE_RMS = 0.0035

# Once speech is active, tolerate a short drop below the continuation
# threshold before treating it as silence.
SPEECH_RELEASE_SEC = 0.35

STARTUP_GREETING_GUARD_SEC = 10.0

ASR_COMMIT_DELAY_SEC = 0.8
ASR_UNSTABLE_TAIL_WORDS = 1
ASR_OVERLAP_MAX_WORDS = 8
FINAL_SILENCE_FLUSH_SEC = 1.2

# Force the pending utterance to final translation when the Finnish source
# has stopped changing, even if music/background audio keeps the RMS gate active.
SOURCE_IDLE_FINALIZE_SEC = 1.5

# Do not cut a real continuing sentence after only 1.5 s just because
# Whisper has not committed a new word yet.
SOURCE_IDLE_WHILE_SPEECH_SEC = 3.0

# Suppress common Whisper phantom endings only after an idle gap.
HALLUCINATION_TAIL_IDLE_SEC = 1.5
HALLUCINATION_NAME_IDLE_SEC = 2.5

COMMIT_TIMESTAMP_TOLERANCE_SEC = 0.03

# Automatic session glossary.
# Built from accepted FI/EN transcript history, not from one noisy ASR chunk.
ENABLE_AUTO_GLOSSARY = False
GLOSSARY_MIN_HISTORY_PAIRS = 5
GLOSSARY_BUILD_EVERY_ACCEPTED = 6
GLOSSARY_MAX_HISTORY_PAIRS = 30
GLOSSARY_MAX_TERMS = 20
GLOSSARY_MIN_CONFIDENCE = 0.80

# =========================
# Per-test run logging
# =========================
# Each execution creates its own folder, so terminal scrollback/UI limits do not
# make us lose the full Finnish/English transcript or timing data.
SCRIPT_PATH = Path(__file__).resolve()
GLOSSARY_DIR = SCRIPT_PATH.parent / "glossaries"
TEST_RUNS_ROOT = SCRIPT_PATH.parent / "test_runs"
RUN_STARTED_AT = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_NAME = f"{RUN_STARTED_AT}_{SCRIPT_PATH.stem}"
RUN_DIR = TEST_RUNS_ROOT / RUN_NAME
RUN_LOG_PATH = RUN_DIR / "translation_session_log.txt"
RUN_EVENTS_PATH = RUN_DIR / "events.jsonl"
RUN_METADATA_PATH = RUN_DIR / "run_metadata.json"
RUN_NOTES_PATH = RUN_DIR / "notes.md"

AUDIO_RECORDING_PATH = RUN_DIR / "browser_audio_16khz.wav"
AUDIO_GATE_CSV_PATH = RUN_DIR / "audio_gate.csv"
RUN_BUNDLE_PATH = TEST_RUNS_ROOT / f"{RUN_NAME}.zip"

RUN_LOG_LOCK = threading.Lock()
AUDIO_RECORDING_LOCK = threading.RLock()
AUDIO_GATE_LOG_LOCK = threading.Lock()

audio_wave_writer = None
test_recording_finalized = False


def init_audio_recording():
    global audio_wave_writer

    with AUDIO_RECORDING_LOCK:
        if audio_wave_writer is not None:
            return

        RUN_DIR.mkdir(parents=True, exist_ok=True)

        audio_wave_writer = wave.open(str(AUDIO_RECORDING_PATH), "wb")
        audio_wave_writer.setnchannels(1)
        audio_wave_writer.setsampwidth(2)
        audio_wave_writer.setframerate(16000)

        print(f"[audio recording] {AUDIO_RECORDING_PATH}", flush=True)


def append_audio_recording(chunk_bytes: bytes):
    """
    Write audio in a crash-tolerant way.

    writeframes() updates the WAV data length, and flushing the underlying file
    makes the recording visible on disk while the backend is still running.
    """
    if not chunk_bytes:
        return

    with AUDIO_RECORDING_LOCK:
        if test_recording_finalized:
            return

        if audio_wave_writer is None:
            init_audio_recording()

        audio_wave_writer.writeframes(chunk_bytes)

        underlying_file = getattr(audio_wave_writer, "_file", None)
        if underlying_file is not None and hasattr(underlying_file, "flush"):
            underlying_file.flush()


def close_audio_recording():
    global audio_wave_writer

    with AUDIO_RECORDING_LOCK:
        if audio_wave_writer is None:
            return

        try:
            audio_wave_writer.close()
        finally:
            audio_wave_writer = None

        print(f"[audio recording closed] {AUDIO_RECORDING_PATH}", flush=True)


def init_audio_gate_log():
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    with AUDIO_GATE_LOG_LOCK:
        with AUDIO_GATE_CSV_PATH.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "wall_time",
                "audio_time_s",
                "recent_rms",
                "window_rms",
                "noise_floor_rms",
                "speech_start_threshold",
                "speech_continue_threshold",
                "speech_active_before",
                "above_threshold",
            ])

    print(f"[audio gate log] {AUDIO_GATE_CSV_PATH}", flush=True)


def append_audio_gate_log(
    *,
    audio_time_s: float,
    recent_rms: float,
    window_rms: float,
    noise_floor_rms: float,
    speech_start_threshold: float,
    speech_continue_threshold: float,
    speech_active_before: bool,
    above_threshold: bool,
):
    with AUDIO_GATE_LOG_LOCK:
        with AUDIO_GATE_CSV_PATH.open("a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(timespec="milliseconds"),
                f"{audio_time_s:.3f}",
                f"{recent_rms:.8f}",
                f"{window_rms:.8f}",
                f"{noise_floor_rms:.8f}",
                f"{speech_start_threshold:.8f}",
                f"{speech_continue_threshold:.8f}",
                int(speech_active_before),
                int(above_threshold),
            ])


def create_test_bundle():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    TEST_RUNS_ROOT.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(
            RUN_BUNDLE_PATH,
            "w",
            compression=zipfile.ZIP_DEFLATED,
        ) as bundle:
            for path in sorted(RUN_DIR.rglob("*")):
                if path.is_file():
                    bundle.write(path, arcname=path.relative_to(RUN_DIR))

        print(f"[test bundle ready] {RUN_BUNDLE_PATH}", flush=True)
    except Exception as exc:
        print(f"[test bundle error] {type(exc).__name__}: {exc}", flush=True)


def finalize_test_recording(reason: str):
    """
    Finalize the current test exactly once.

    In normal browser use, pressing Stop closes the 8888 WebSocket, which calls
    this function. Ctrl+C remains a fallback.
    """
    global test_recording_finalized

    with AUDIO_RECORDING_LOCK:
        if test_recording_finalized:
            return

        test_recording_finalized = True

    print(f"[test recording finalizing] reason={reason}", flush=True)
    close_audio_recording()
    create_test_bundle()


atexit.register(close_audio_recording)


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def init_test_run_folder():
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    init_audio_recording()
    init_audio_gate_log()

    metadata = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "script": str(SCRIPT_PATH),
        "run_name": RUN_NAME,
        "model_name": MODEL_NAME,
        "language": LANGUAGE,
        "translation_mode": TRANSLATION_MODE,
        "qwen_model": QWEN_MODEL,
        "step_sec": STEP_SEC,
        "window_sec": WINDOW_SEC,
        "safety_delay_sec": SAFETY_DELAY,
        "adaptive_audio_gate": True,
        "noise_frame_ms": NOISE_FRAME_MS,
        "noise_percentile": NOISE_PERCENTILE,
        "speech_start_noise_ratio": SPEECH_START_NOISE_RATIO,
        "speech_continue_noise_ratio": SPEECH_CONTINUE_NOISE_RATIO,
        "min_speech_start_rms": MIN_SPEECH_START_RMS,
        "min_speech_continue_rms": MIN_SPEECH_CONTINUE_RMS,
        "speech_release_sec": SPEECH_RELEASE_SEC,
        "asr_commit_delay_sec": ASR_COMMIT_DELAY_SEC,
        "asr_unstable_tail_words": ASR_UNSTABLE_TAIL_WORDS,
        "translation_unit": "growing_source_period_one_shot_final_plus_immediate_common_prefix",
        "qwen_max_sentence_words": QWEN_MAX_SENTENCE_WORDS,
        "qwen_max_silence_flush_words": QWEN_MAX_SILENCE_FLUSH_WORDS,
        "qwen_lookahead_words": QWEN_LOOKAHEAD_WORDS,
        "subtitle_max_chars": SUBTITLE_MAX_CHARS,
        "auto_glossary_enabled": ENABLE_AUTO_GLOSSARY,
        "glossary_build_every_accepted": GLOSSARY_BUILD_EVERY_ACCEPTED,
        "glossary_min_confidence": GLOSSARY_MIN_CONFIDENCE,
        "domain_glossaries_enabled": ENABLE_DOMAIN_GLOSSARIES,
        "domain_glossary_dir": str(GLOSSARY_DIR),
        "domain_glossary_min_score": DOMAIN_GLOSSARY_MIN_SCORE,
        "domain_glossary_max_active": DOMAIN_GLOSSARY_MAX_ACTIVE,
        "audio_recording_path": str(AUDIO_RECORDING_PATH),
        "audio_gate_csv_path": str(AUDIO_GATE_CSV_PATH),
        "run_bundle_path": str(RUN_BUNDLE_PATH),
    }

    RUN_METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if not RUN_NOTES_PATH.exists():
        RUN_NOTES_PATH.write_text(
            "# Test notes\n\n"
            f"Run: {RUN_NAME}\n\n"
            "## What changed\n"
            "- \n\n"
            "## Audio/source\n"
            "- \n\n"
            "## Result\n"
            "- Latency:\n"
            "- Translation quality:\n"
            "- Dropped chunks:\n"
            "- Repetition:\n"
            "- Problems noticed:\n\n"
            "## Decision\n"
            "- Keep / reject / modify:\n",
            encoding="utf-8",
        )

    print(f"[test run folder] {RUN_DIR}", flush=True)
    append_test_log("RUN_START", metadata=metadata)


def append_test_log(event_type: str, **fields):
    """
    Write both a human-readable log and machine-readable JSONL event.

    Important: call this only with real variables that exist at that point,
    e.g. consumed_fi and translation_en inside apply_translation_result().
    """
    timestamp = now_str()

    event = {
        "ts": timestamp,
        "event": event_type,
        **fields,
    }

    with RUN_LOG_LOCK:
        RUN_DIR.mkdir(parents=True, exist_ok=True)

        with RUN_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] {event_type}\n")
            for key, value in fields.items():
                f.write(f"{key}: {value}\n")
            f.write("\n")

        with RUN_EVENTS_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")


def audio_rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0

    return float(np.sqrt(np.mean(np.square(audio))))


def estimate_noise_floor(
    audio: np.ndarray,
    sample_rate: int = 16000,
) -> float:
    """
    Estimate the current background level from the quieter short frames in the
    rolling audio window.

    Important:
    - this is only a measurement;
    - it does not modify or remove any audio;
    - Whisper still receives the original audio window unchanged.
    """
    if audio.size == 0:
        return 0.0

    frame_samples = max(
        1,
        int(sample_rate * NOISE_FRAME_MS / 1000),
    )

    if len(audio) < frame_samples:
        return audio_rms(audio)

    usable_samples = (len(audio) // frame_samples) * frame_samples
    frames = audio[-usable_samples:].reshape(-1, frame_samples)

    frame_rms = np.sqrt(
        np.mean(
            np.square(frames),
            axis=1,
        )
    )

    return float(
        np.percentile(
            frame_rms,
            NOISE_PERCENTILE,
        )
    )


def normalize_text_for_filter(text: str) -> str:
    words = re.findall(r"\w+", text.lower())
    return " ".join(words).strip()

def format_recent_english_tail(
    history_pairs,
    current_subtitle_line: str = "",
    max_chars: int = 420,
) -> str:
    """
    Compact English flow context for Qwen.

    This is different from term memory:
    - term memory helps terminology
    - English tail helps grammar and natural continuation
    """

    parts = []

    for _fi, en in history_pairs[-3:]:
        en = (en or "").strip()
        if en:
            parts.append(en)

    current = (current_subtitle_line or "").strip()

    if current and current != "(empty)":
        if not parts or parts[-1] != current:
            parts.append(current)

    text = " ".join(parts).strip()

    if not text:
        return "(none)"

    if len(text) > max_chars:
        text = text[-max_chars:].strip()

    return text

def format_recent_finnish_tail(
    history_pairs,
    max_chars: int = 260,
) -> str:
    """
    Compact Finnish source context for Qwen.

    English tail helps output flow.
    Finnish tail helps Qwen see whether the current chunk continues
    an earlier Finnish clause.
    """

    parts = []

    for fi, _en in history_pairs[-3:]:
        fi = (fi or "").strip()
        if fi:
            parts.append(fi)

    text = " ".join(parts).strip()

    if not text:
        return "(none)"

    if len(text) > max_chars:
        text = text[-max_chars:].strip()

    return text


def format_term_memory(term_memory: list[dict]) -> str:
    if not term_memory:
        return "(none)"

    lines = []

    for item in term_memory[-TERM_MEMORY_MAX:]:
        fi = item.get("fi", "").strip()
        en = item.get("en", "").strip()

        if fi and en:
            lines.append(f"- {fi} = {en}")

    return "\n".join(lines) if lines else "(none)"

def format_session_glossary(session_glossary: list[dict], max_terms: int = 12) -> str:
    if not session_glossary:
        return "(none yet)"

    lines = []

    for item in session_glossary[-max_terms:]:
        fi = str(item.get("canonical_fi", "")).strip()
        en = str(item.get("en", "")).strip()
        variants = item.get("variants_seen", [])
        confidence = item.get("confidence", "")

        if not fi or not en:
            continue

        variant_text = ""

        if isinstance(variants, list):
            clean_variants = [
                str(v).strip()
                for v in variants
                if str(v).strip() and normalize_text_for_filter(str(v)) != normalize_text_for_filter(fi)
            ]

            if clean_variants:
                variant_text = f" | variants/ASR: {', '.join(clean_variants[:6])}"

        lines.append(f"- {fi} = {en}{variant_text} | confidence: {confidence}")

    return "\n".join(lines) if lines else "(none yet)"


def safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def merge_session_glossary(existing: list[dict], proposed: list[dict]) -> list[dict]:
    if not isinstance(proposed, list):
        return existing

    merged = list(existing)

    for item in proposed:
        if not isinstance(item, dict):
            continue

        fi = str(item.get("canonical_fi", "")).strip()
        en = str(item.get("en", "")).strip()
        confidence = safe_float(item.get("confidence", 0.0))

        if not fi or not en:
            continue

        if confidence < GLOSSARY_MIN_CONFIDENCE:
            continue

        # Do not store long phrases/sentences as glossary terms.
        if len(normalize_text_for_filter(fi).split()) > 4:
            continue

        variants = item.get("variants_seen", [])

        if not isinstance(variants, list):
            variants = []

        fi_norm = normalize_text_for_filter(fi)
        variant_norms = {
            normalize_text_for_filter(v)
            for v in variants
            if normalize_text_for_filter(str(v))
        }

        existing_index = None

        for i, old in enumerate(merged):
            old_fi = str(old.get("canonical_fi", "")).strip()
            old_fi_norm = normalize_text_for_filter(old_fi)

            old_variant_norms = {
                normalize_text_for_filter(v)
                for v in old.get("variants_seen", [])
                if normalize_text_for_filter(str(v))
            }

            # Merge if Qwen recognizes this as the same term or alias.
            if (
                fi_norm == old_fi_norm
                or fi_norm in old_variant_norms
                or old_fi_norm in variant_norms
                or bool(variant_norms.intersection(old_variant_norms))
            ):
                existing_index = i
                break

        new_entry = {
            "canonical_fi": fi,
            "en": en,
            "variants_seen": sorted(set(
                [fi] + [str(v).strip() for v in variants if str(v).strip()]
            )),
            "confidence": confidence,
            "evidence": str(item.get("evidence", "")).strip(),
        }

        if existing_index is not None:
            old = merged.pop(existing_index)

            combined_variants = sorted(set(
                old.get("variants_seen", []) + new_entry["variants_seen"]
            ))

            # Keep newer English if confidence is higher, otherwise keep old.
            old_conf = safe_float(old.get("confidence", 0.0))

            if old_conf > confidence:
                new_entry["en"] = old.get("en", en)
                new_entry["evidence"] = old.get("evidence", "")

            new_entry["confidence"] = max(old_conf, confidence)
            new_entry["variants_seen"] = combined_variants

        merged.append(new_entry)

    return merged[-GLOSSARY_MAX_TERMS:]

def load_domain_glossaries(glossary_dir: Path) -> list[dict]:
    """
    Load prepared domain glossaries from ./glossaries/*,json.

    Runtime format:
    [
     {
        "id": "...",
        "name": "...",
        "description": "...",
        "keywords_fi": [...],
        "keywords_en": [...],
        "terms": [{"fi": "...", "en": "...", "notes": "..."}]
     }
    ] 
    """
    if not ENABLE_DOMAIN_GLOSSARIES:
        return []

    if not glossary_dir.exists():
        print(f"[DOMAIN_GLOSSARY] folder not found: {glossary_dir}")
        return []
    
    glossaries = []

    for path in sorted(glossary_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))

            if not isinstance(data,dict):
                print(f"[DOMAIN_GLOSSARY_SKIP] not object: {path}")
                continue
            
            data["_path"] = str(path)
            glossaries.append(data)

        except Exception as e:
            print(f"[DOMAIN_GLOSSARY_LOAD_ERROR] {path}: {e}")

    print(f"[DOMAIN_GLOSSARY] loaded {len(glossaries)} files from {glossary_dir}")

    for glossary in glossaries:
        print(
            f"[DOMAIN_GLOSSARY_FILE] "
            f"{glossary.get('id', '?')} - {glossary.get('name', '?')}"
        )

    return glossaries

def _contains_termish_match(recent_norm: str, recent_tokens: list[str], term: str) -> bool:
    """
    Lightweight matching for Finnish ASR.

    It handles:
    - exact normalized substring
    - inflected starts: kenno -> kennosta / kennoista
    - some ASR partial variation if the beginning is stable

    This is intentionally simple and fast.
    """
    term_norm = normalize_text_for_filter(term)

    if not term_norm:
        return False

    # Avoid very short false matches, e.g. "AI" inside random words.
    if len(term_norm) <= 2:
        return False

    if term_norm in recent_norm:
        return True

    # Single-word fuzzy-ish prefix match.
    if " " not in term_norm:
        # Use at least first 5 chars when possible.
        prefix_len = min(len(term_norm), 5)
        prefix = term_norm[:prefix_len]

        if len(prefix) >= 4:
            for token in recent_tokens:
                if token.startswith(prefix):
                    return True

    return False


def score_domain_glossary(glossary: dict, recent_fi_text: str) -> tuple[int, list[str]]:
    """
    Score one prepared glossary against recent Finnish ASR text.

    Higher score = more relevant.
    """
    recent_norm = normalize_text_for_filter(recent_fi_text)
    recent_tokens = recent_norm.split()

    if not recent_norm:
        return 0, []

    score = 0
    hits = []

    # Strong signal: glossary terms.
    for term in glossary.get("terms", []):
        if not isinstance(term, dict):
            continue

        fi = str(term.get("fi", "")).strip()

        if not fi:
            continue

        if _contains_termish_match(recent_norm, recent_tokens, fi):
            score += 4
            hits.append(fi)

    # Medium signal: Finnish keywords.
    for keyword in glossary.get("keywords_fi", []):
        keyword = str(keyword).strip()

        if not keyword:
            continue

        if _contains_termish_match(recent_norm, recent_tokens, keyword):
            score += 2
            hits.append(keyword)

    # Avoid inflated duplicate hit display.
    clean_hits = []
    seen = set()

    for hit in hits:
        key = normalize_text_for_filter(hit)
        if key and key not in seen:
            seen.add(key)
            clean_hits.append(hit)

    return score, clean_hits[:12]


def select_active_domain_glossaries(
    all_glossaries: list[dict],
    recent_fi_text: str,
) -> list[dict]:
    """
    Select top relevant prepared glossaries from recent Finnish speech.
    """
    if not ENABLE_DOMAIN_GLOSSARIES or not all_glossaries:
        return []

    scored = []

    for glossary in all_glossaries:
        score, hits = score_domain_glossary(glossary, recent_fi_text)

        if score >= DOMAIN_GLOSSARY_MIN_SCORE:
            item = dict(glossary)
            item["_score"] = score
            item["_hits"] = hits
            scored.append(item)

    scored.sort(key=lambda x: x.get("_score", 0), reverse=True)

    return scored[:DOMAIN_GLOSSARY_MAX_ACTIVE]


def format_active_domain_glossaries(active_glossaries: list[dict]) -> str:
    """
    Format only the active glossary terms for Qwen.

    Keep it compact so it does not explode prompt size.
    """
    if not active_glossaries:
        return "(none active)"

    sections = []

    for glossary in active_glossaries:
        name = glossary.get("name", glossary.get("id", "unknown"))
        score = glossary.get("_score", 0)
        hits = glossary.get("_hits", [])

        lines = [
            f"{name} | score={score} | matched={', '.join(hits[:8]) if hits else 'none'}"
        ]

        terms_added = 0

        for term in glossary.get("terms", []):
            if not isinstance(term, dict):
                continue

            fi = str(term.get("fi", "")).strip()
            en = str(term.get("en", "")).strip()
            notes = str(term.get("notes", "")).strip()

            if not fi or not en:
                continue

            if notes:
                lines.append(f"- {fi} = {en} ({notes})")
            else:
                lines.append(f"- {fi} = {en}")

            terms_added += 1

            if terms_added >= DOMAIN_GLOSSARY_MAX_TERMS_PER_GLOSSARY:
                break

        sections.append("\n".join(lines))

    return "\n\n".join(sections)

def update_term_memory(
    term_memory: list[dict],
    new_terms,
) -> list[dict]:
    """
    Keep a tiny rolling term memory from the current audio only.
    This is not a preloaded glossary.
    """

    if not isinstance(new_terms, list):
        return term_memory

    updated = list(term_memory)

    for item in new_terms[:TERM_OUTPUT_MAX]:
        if not isinstance(item, dict):
            continue

        fi = str(item.get("fi", "")).strip()
        en = str(item.get("en", "")).strip()

        if not fi or not en:
            continue

        fi_norm = normalize_text_for_filter(fi)

        if not fi_norm:
            continue

        # Avoid storing long phrases or random whole sentences.
        if len(fi_norm.split()) > 5:
            continue

        existing_index = None

        for i, old in enumerate(updated):
            if normalize_text_for_filter(old.get("fi", "")) == fi_norm:
                existing_index = i
                break

        new_entry = {
            "fi": fi,
            "en": en,
        }

        if existing_index is not None:
            # Replace and move to end, so newer correction wins.
            updated.pop(existing_index)

        updated.append(new_entry)

    return updated[-TERM_MEMORY_MAX:]

def drop_committed_exact_overlap(
    committed_words: list[str],
    new_items: list[dict],
    max_overlap: int = ASR_OVERLAP_MAX_WORDS,
) -> list[dict]:
    """
    Remove exact repeated overlap between already committed source words
    and the beginning of the new Whisper window.

    Example:
        committed tail: Kun lähdetään liikkeelle
        new items:      liikkeelle miettimään näitä kameroita
        -> drop duplicate "liikkeelle" only if it exactly overlaps.

    No fuzzy matching. No glossary. No semantic cleanup.
    """
    if not committed_words or not new_items:
        return new_items

    committed_norm = [normalize_word(w) for w in committed_words]
    new_norm = [normalize_word(item["word"]) for item in new_items]

    max_k = min(max_overlap, len(committed_norm), len(new_norm))

    for k in range(max_k, 0, -1):
        if committed_norm[-k:] == new_norm[:k]:
            dropped = detokenize([item["word"] for item in new_items[:k]])
            print("[ASR_EXACT_OVERLAP_DROP]", dropped)
            return new_items[k:]

    return new_items

def commit_ready_asr_words(
    words: list[dict],
    window_start_time: float,
    current_audio_time: float,
    last_committed_end_time: float,
    committed_words: list[str],
    force_final: bool = False,
) -> tuple[list[str], float]:
    """
    Commit words from the latest Whisper window.

    Normal mode:
    - only words older than ASR_COMMIT_DELAY_SEC
    - keep a short unstable tail uncommitted

    Final mode:
    - used after silence
    - flush all ready words
    """

    commit_before_time = current_audio_time - ASR_COMMIT_DELAY_SEC

    ready_items = []

    for item in words:
        word = item["word"].strip()

        if not word:
            continue

        abs_start = window_start_time + float(item["start"])
        abs_end = window_start_time + float(item["end"])

        # Tiny tolerance prevents re-committing the same word when Whisper
        # timestamp shifts slightly across windows.
        if abs_end <= last_committed_end_time + COMMIT_TIMESTAMP_TOLERANCE_SEC:
            continue

        if abs_end > commit_before_time:
            continue

        ready_items.append({
            "word": word,
            "abs_start": abs_start,
            "abs_end": abs_end,
        })

    ready_items = drop_committed_exact_overlap(
        committed_words,
        ready_items,
    )

    if not force_final and len(ready_items) > ASR_UNSTABLE_TAIL_WORDS:
        ready_items = ready_items[:-ASR_UNSTABLE_TAIL_WORDS]
    elif not force_final:
        ready_items = []

    if not ready_items:
        return [], last_committed_end_time

    new_words = [item["word"] for item in ready_items]
    newest_end_time = ready_items[-1]["abs_end"]

    committed_words.extend(new_words)

    return new_words, newest_end_time

def is_common_silence_hallucination(text: str) -> bool:
    clean = normalize_text_for_filter(text)

    common = {
        "kiitos",
        "kiitos paljon",
        "kiitoksia",
        "tervetuloa",
        "moi",
        "moi moi",
        "hyvää päivää",
    }

    return clean in common

def is_end_hallucination(text: str) -> bool:
    clean = normalize_text_for_filter(text)

    end_phrases = {
        "kiitos kun katsoit",
        "kiitos kun katsoit videon",
        "kiitos kun katsoitte",
        "kiitos kun katsoitte videon",
        "kiitos kun kuuntelit",
        "kiitos kun kuuntelitte",
        "tilaa kanava",
        "nähdään seuraavassa videossa",
    }

    return clean in end_phrases


def strip_known_hallucination_tail(
    words: list[dict],
    source_idle_age: float | None,
) -> list[dict]:
    """
    Remove common Whisper phantom phrases only when they occur at the END
    of a rolling window after the real source has been idle.

    Legitimate words before the phantom suffix remain untouched.
    """
    if not words or source_idle_age is None:
        return words

    normalized = [normalize_word(item.get("word", "")) for item in words]

    common_tails = [
        ("kiitos", "kun", "katsoit", "videon"),
        ("kiitos", "kun", "katsoitte", "videon"),
        ("kiitos", "kun", "katsoit"),
        ("kiitos", "kun", "katsoitte"),
        ("kiitos", "katsoit"),
        ("kiitos", "kun"),
        ("tervetuloa", "mukaan"),
        ("kiitos",),
    ]

    if source_idle_age >= HALLUCINATION_TAIL_IDLE_SEC:
        for tail in common_tails:
            n = len(tail)
            if len(normalized) >= n and tuple(normalized[-n:]) == tail:
                dropped = detokenize(
                    [item.get("word", "") for item in words[-n:]]
                )
                print(
                    "[ASR_HALLUCINATION_TAIL_DROP] "
                    f"idle={source_idle_age:.2f}s text={dropped}",
                    flush=True,
                )
                return words[:-n]

    # Heikki can be a real name, so only suppress it after a longer idle gap.
    if (
        source_idle_age >= HALLUCINATION_NAME_IDLE_SEC
        and normalized
        and normalized[-1] == "heikki"
    ):
        print(
            "[ASR_HALLUCINATION_TAIL_DROP] "
            f"idle={source_idle_age:.2f}s text={words[-1].get('word', '')}",
            flush=True,
        )
        return words[:-1]

    return words


def looks_like_asr_fragment(word: str) -> bool:
    """
    Avoid ending a micro subtitle on common partial-word fragments.
    This is intentionally heuristic.
    """
    clean = normalize_word(word)

    if not clean:
        return True

    safe_short_words = {
        "on", "ei", "ja", "se", "me", "te", "he", "nyt", "kun",
        "jos", "niin", "eli", "että", "tai", "vai", "myös",
    }

    if len(clean) <= 3 and clean not in safe_short_words:
        return True

    known_fragments = {
        "koh", "huoltov", "olosuhte", "toipum", "järjestel",
        "matemaattis", "luonnontieteellis", "riippum",
    }

    if clean in known_fragments:
        return True

    return False

def decode_and_resample(audio_data, original_sample_rate, target_sample_rate):
    if original_sample_rate == target_sample_rate:
        return audio_data

    audio_np = np.frombuffer(audio_data, dtype=np.int16)

    num_original_samples = len(audio_np)
    num_target_samples = int(
        num_original_samples * target_sample_rate / original_sample_rate
    )

    resampled_audio = resample(audio_np, num_target_samples)

    return resampled_audio.astype(np.int16).tobytes()


def append_browser_audio_chunk(chunk_bytes: bytes):
    """
    Browser sends 16-bit PCM mono audio.
    Record the same 16 kHz PCM stream used by Faster-Whisper, then store it as
    float32 in the rolling processing buffer.
    """
    global total_samples_seen

    append_audio_recording(chunk_bytes)

    audio_int16 = np.frombuffer(chunk_bytes, dtype=np.int16)

    if audio_int16.size == 0:
        return

    audio_float32 = audio_int16.astype(np.float32) / 32768.0

    with audio_lock:
        audio_chunks.append(audio_float32)
        total_samples_seen += len(audio_float32)

        max_samples = int((WINDOW_SEC + 5.0) * 16000)

        joined = np.concatenate(list(audio_chunks))

        if len(joined) > max_samples:
            joined = joined[-max_samples:]

        audio_chunks.clear()
        audio_chunks.append(joined)

async def browser_data_handler(websocket):
    print("[browser audio] Data client connected", flush=True)

    try:
        async for message in websocket:
            if not isinstance(message, bytes):
                print("[browser audio] non-binary message ignored", flush=True)
                continue

            metadata_length = int.from_bytes(message[:4], byteorder="little")
            metadata_json = message[4:4 + metadata_length].decode("utf-8")
            metadata = json.loads(metadata_json)

            sample_rate = int(metadata["sampleRate"])
            chunk = message[4 + metadata_length:]

            if sample_rate != 16000:
                chunk = decode_and_resample(chunk, sample_rate, 16000)

            append_browser_audio_chunk(chunk)

    except websockets.exceptions.ConnectionClosed:
        pass

    finally:
        print("[browser audio] Data client disconnected", flush=True)

        # The UI Stop button closes the 8888 socket. Use that as the normal
        # end-of-test signal so the WAV and ZIP are finalized immediately.
        finalize_test_recording("browser_audio_disconnected")


async def browser_control_handler(websocket):
    print("[browser control] Control client connected", flush=True)

    try:
        async for message in websocket:
            print("[browser control]", message, flush=True)

            try:
                payload = json.loads(message)
            except Exception:
                payload = {}

            if payload.get("type") == "set_mode":
                try:
                    reply = set_translation_mode(payload.get("mode", ""))
                except Exception as exc:
                    reply = {"type": "mode_error", "error": str(exc)}
                await websocket.send(json.dumps(reply))
                continue

            await websocket.send(json.dumps({
                "status": "success",
                "message": "accepted by Faster-Whisper live server"
            }))

    except websockets.exceptions.ConnectionClosed:
        print("[browser control] Control client disconnected", flush=True)


async def start_browser_audio_servers():
    control_server = await websockets.serve(
        browser_control_handler,
        "0.0.0.0",
        BROWSER_CONTROL_PORT,
    )

    data_server = await websockets.serve(
        browser_data_handler,
        "0.0.0.0",
        BROWSER_DATA_PORT,
    )

    print(f"[browser control] started on ws://0.0.0.0:{BROWSER_CONTROL_PORT}")
    print(f"[browser audio] started on ws://0.0.0.0:{BROWSER_DATA_PORT}")

    return control_server, data_server
    
def normalize_word(word: str) -> str:
    return (
        word.lower()
        .strip()
        .strip(".,!?;:()[]{}\"'")
    )

def is_repetition_hallucination(text: str) -> bool:
    """
    Skip obvious Whisper repetition loops like:
    'yksi yksi yksi yksi yksi yksi...'
    """
    words = re.findall(r"\w+", text.lower())

    if len(words) < 8:
        return False

    # If same word appears too many times in a row, skip this window.
    repeat_count = 1
    previous = None

    for word in words:
        if word == previous:
            repeat_count += 1
            if repeat_count >= 5:
                return True
        else:
            repeat_count = 1
            previous = word

    return False


def detect_recent_human_speech(audio: np.ndarray):
    """
    Use faster-whisper's bundled Silero VAD only as a speech PRESENCE check.

    The audio passed to Whisper remains the original unmodified rolling window.
    Returns:
        (has_speech, total_speech_ms, speech_chunks)
    """
    if audio is None or len(audio) == 0:
        return False, 0.0, []

    options = VadOptions(
        threshold=SILERO_VAD_THRESHOLD,
        min_speech_duration_ms=SILERO_MIN_SPEECH_DURATION_MS,
        min_silence_duration_ms=SILERO_MIN_SILENCE_DURATION_MS,
        speech_pad_ms=SILERO_SPEECH_PAD_MS,
    )

    chunks = get_speech_timestamps(
        audio.astype(np.float32),
        options,
        sampling_rate=16000,
    )

    speech_samples = sum(
        max(0, int(chunk["end"]) - int(chunk["start"]))
        for chunk in chunks
    )
    speech_ms = speech_samples * 1000.0 / 16000.0

    return (
        speech_ms >= SILERO_MIN_TOTAL_SPEECH_MS,
        speech_ms,
        chunks,
    )


def transcribe_window(model, audio_window: np.ndarray):
    """
    Return both raw text and timestamped words from this audio window.
    """
    segments, info = model.transcribe(
        audio_window.astype(np.float32),
        language=LANGUAGE,
        task="transcribe",
        beam_size=3,
        temperature=0,
        condition_on_previous_text=False,
        vad_filter=False,
        word_timestamps=True,
        max_new_tokens=64,
    )

    raw_parts = []
    timestamped_words = []

    for segment in segments:
        no_speech_prob = float(
            getattr(segment, "no_speech_prob", 0.0) or 0.0
        )
        avg_logprob = float(
            getattr(segment, "avg_logprob", 0.0) or 0.0
        )

        reject_segment = (
            no_speech_prob > ASR_NO_SPEECH_PROB_THRESHOLD
            and avg_logprob < ASR_LOW_LOGPROB_THRESHOLD
        )

        if reject_segment:
            print(
                "[ASR_SEGMENT_REJECT] "
                f"no_speech_prob={no_speech_prob:.3f} "
                f"avg_logprob={avg_logprob:.3f} "
                f"text={segment.text.strip()}",
                flush=True,
            )
            continue

        text = segment.text.strip()
        if text:
            raw_parts.append(text)

        if segment.words:
            for word in segment.words:
                if word.start is None or word.end is None:
                    continue

                clean_word = word.word.strip()

                if not clean_word:
                    continue

                timestamped_words.append(
                    {
                        "word": clean_word,
                        "start": float(word.start),
                        "end": float(word.end),
                    }
                )

    raw_text = " ".join(raw_parts).strip()
    return raw_text, timestamped_words

def detokenize(words) -> str:
    text = " ".join(words)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = text.replace(" ...", "...")
    return text.strip()

def build_provisional_lookahead_words(
    last_words: list[dict],
    last_window_start_time: float,
    last_committed_end_time: float,
    max_words: int,
) -> list[str]:
    """
    Extract the latest uncommitted Whisper words as context only.

    These words are NOT consumed and NOT displayed. They only help Qwen
    avoid awkward grammar when the committed chunk is part of a longer clause.
    """
    if max_words <= 0 or not last_words:
        return []

    lookahead = []

    for item in last_words:
        word = str(item.get("word", "")).strip()

        if not word:
            continue

        abs_end = last_window_start_time + float(item.get("end", 0.0))

        if abs_end <= last_committed_end_time + COMMIT_TIMESTAMP_TOLERANCE_SEC:
            continue

        lookahead.append(word)

        if len(lookahead) >= max_words:
            break

    return lookahead

def count_prefix_words_for_consumed_fi(candidate_words, consume_fi: str):
    """
    Qwen returns consume_fi as an exact Finnish prefix.
    This function finds how many candidate_words that prefix corresponds to.

    Returns:
        int word count, or None if consume_fi is not a valid prefix.
    """

    consume_norm = normalize_text_for_filter(consume_fi)

    if not consume_norm:
        return None

    for end_index in range(1, len(candidate_words) + 1):
        candidate_prefix = detokenize(candidate_words[:end_index])
        candidate_norm = normalize_text_for_filter(candidate_prefix)

        if candidate_norm == consume_norm:
            return end_index

    return None


def trailing_punctuation(token: str) -> str:
    token = token.strip()

    if token.endswith("..."):
        return "..."

    if token and token[-1] in ".,!?":
        return token[-1]

    return ""


def patch_pending_punctuation_from_raw(
    committed_words,
    pending_start_word_index: int,
    raw_text: str,
) -> bool:
    """
    Patch punctuation into untranslated pending words if the latest raw Whisper
    window shows that punctuation.

    This does not rewrite displayed subtitles.
    It only fixes internal Finnish pending text before Qwen sees it.
    """

    if not raw_text:
        return False

    if pending_start_word_index >= len(committed_words):
        return False

    raw_tokens = raw_text.split()
    raw_clean = [normalize_word(token) for token in raw_tokens]

    pending_words = committed_words[pending_start_word_index:]
    pending_clean = [normalize_word(word) for word in pending_words]

    changed = False

    for pending_i, current_word in enumerate(pending_words):
        absolute_i = pending_start_word_index + pending_i

        # Already has punctuation.
        if current_word.endswith((".", "!", "?", ",")):
            continue

        clean_current = pending_clean[pending_i]

        if not clean_current:
            continue

        best_punct = ""

        for raw_i, clean_raw in enumerate(raw_clean):
            if clean_raw != clean_current:
                continue

            punct = trailing_punctuation(raw_tokens[raw_i])

            if not punct:
                continue

            # Use neighbor context to avoid patching the wrong duplicate word.
            score = 0

            if (
                pending_i > 0
                and raw_i > 0
                and pending_clean[pending_i - 1] == raw_clean[raw_i - 1]
            ):
                score += 1

            if (
                pending_i + 1 < len(pending_clean)
                and raw_i + 1 < len(raw_clean)
                and pending_clean[pending_i + 1] == raw_clean[raw_i + 1]
            ):
                score += 1

            if score > 0:
                best_punct = punct
                break

        if best_punct:
            patched_word = current_word.rstrip(".,!?") + best_punct

            if patched_word != current_word:
                committed_words[absolute_i] = patched_word
                print(f"[PUNCT_PATCH] {current_word} -> {patched_word}")
                changed = True

    return changed 

def sanitize_qwen_translation(text: str) -> str:
    """
    Clean Qwen output before display.

    Prevent ugly joins like:
        means......whether
        hold up,...authorities
    """
    text = (text or "").strip()
    text = re.sub(r"^(\.\.\.|…)+\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    text = remove_adjacent_duplicate_words(text)
    return text.strip()


def is_safe_consume_end(candidate_words, consume_end, segment_reason: str) -> bool:
    """
    Prevent consuming a likely unfinished ASR fragment.

    If Qwen consumes all candidate words and the final consumed word has no
    punctuation, that final word may be a fragment like:
        koh -> kohdalle
        huoltov -> huoltovarmuuskin
        olosuhte -> olosuhteissa

    So keep a small consume lookahead unconsumed unless the boundary has punctuation.
    """
    if consume_end is None:
        return False

    if consume_end <= 0 or consume_end > len(candidate_words):
        return False

    last_word = candidate_words[consume_end - 1].strip()

    if last_word.endswith((".", "!", "?", ",")):
        return True

    # Realtime micro chunks intentionally allow unpunctuated endings,
    # as long as the segmenter did not end on an obvious fragment.
    if segment_reason in {
        "micro_chunk",
        "normal_micro",
        "normal_micro_safe_end",
        "phrase_chunk",
        "comma_boundary",
        "sentence_punctuation",
        "catchup_safe_word",
        "catchup_comma",
        "catchup_sentence",
        "qwen_context_sentence",
        "qwen_context_comma",
        "qwen_context_window",
        "qwen_context_window_full",
        "qwen_sentence",
        "qwen_sentence_block",
        "qwen_context_block",
        "catchup_sentence_block",
        "catchup_context_block",
        "startup_fast_block",
        "final_flush",
        "silence_clause_flush",
    }:
        return not looks_like_asr_fragment(last_word)

    # Safe if Qwen leaves at least CONSUME_LOOKAHEAD_WORDS after the consumed prefix.
    if consume_end <= len(candidate_words) - CONSUME_LOOKAHEAD_WORDS:
        return True

    return False


def join_text(a: str, b: str) -> str:
    a = (a or "").strip()
    b = sanitize_qwen_translation(b)

    if not a:
        return b

    if not b:
        return a

    # Avoid: "means......whether"
    if a.endswith("..."):
        return (a.rstrip() + " " + b.lstrip()).strip()

    if b[0] in ".,!?;:":
        return (a.rstrip() + b).strip()

    return (a.rstrip() + " " + b).strip()


def extract_json_object(text: str):
    """
    Qwen may sometimes wrap JSON with extra text.
    Try to extract the first JSON object.
    """
    text = text.strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)

    if not match:
        return None

    try:
        return json.loads(match.group(0))
    except Exception:
        return None

def choose_segment_end(
    pending_words,
    pending_age: float,
    blocked_segment_fi: str = None,
):
    """
    Return exactly one punctuation-bounded Finnish sentence.

    Stable ASR words may arrive in micro chunks, but no unpunctuated timer-based
    chunk is sent to Qwen. This avoids grammatically broken English.
    """
    if not pending_words:
        return None, "empty"

    scan_limit = min(len(pending_words), QWEN_MAX_SENTENCE_WORDS)

    # Send the earliest complete sentence, never a growing sentence prefix.
    for i, word in enumerate(pending_words[:scan_limit]):
        if word.endswith((".", "!", "?")):
            return i + 1, "sentence_punctuation"

    # No punctuation yet: keep accumulating. Silence handling is the only fallback.
    return None, "hold_waiting_for_sentence_punctuation"

def remove_adjacent_duplicate_words(text: str) -> str:
    words = text.split()
    cleaned = []

    for word in words:
        current_norm = normalize_word(word)

        if cleaned and normalize_word(cleaned[-1]) == current_norm:
            continue

        cleaned.append(word)

    return " ".join(cleaned)

def tokenize_english(text: str) -> list[str]:
    """Word/punctuation tokens used for stable-prefix comparison."""
    return re.findall(r"\w+(?:['’-]\w+)*|[^\w\s]", (text or "").strip(), flags=re.UNICODE)


def tokenize_english_with_spans(text: str):
    source = text or ""
    matches = list(
        re.finditer(
            r"\w+(?:['’-]\w+)*|[^\w\s]",
            source,
            flags=re.UNICODE,
        )
    )
    tokens = [match.group(0) for match in matches]
    spans = [(match.start(), match.end()) for match in matches]
    return tokens, spans


def exact_token_slice(
    source_text: str,
    token_spans,
    start_token: int,
    end_token: int,
) -> str:
    if end_token <= start_token or not token_spans:
        return ""

    start_char = 0 if start_token == 0 else token_spans[start_token - 1][1]
    end_char = token_spans[end_token - 1][1]
    return source_text[start_char:end_char]


def repair_english_spacing(text: str) -> str:
    """Normalize whitespace without changing apostrophes or quote contents."""
    text = (text or "").strip()
    text = re.sub(r"\s+([.,!?;:%)\]}}])", r"\1", text)
    text = re.sub(r"([({\[])\s+", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def detokenize_english(tokens: list[str]) -> str:
    """Rebuild English while preserving contractions and quoted terms."""
    if not tokens:
        return ""

    result = ""
    quote_open = False
    previous_kind = "start"
    closing_punctuation = {".", ",", "!", "?", ";", ":", "%", ")", "]", "}"}
    opening_punctuation = {"(", "[", "{"}
    quote_tokens = {"'", '"', "‘", "’", "“", "”"}

    for token in tokens:
        if token in quote_tokens:
            if quote_open:
                result = result.rstrip() + token
                quote_open = False
                previous_kind = "closing_quote"
            else:
                if result and not result.endswith((" ", "(", "[", "{")):
                    result += " "
                result += token
                quote_open = True
                previous_kind = "opening_quote"
        elif token in closing_punctuation:
            result = result.rstrip() + token
            previous_kind = "closing_punctuation"
        elif token in opening_punctuation:
            if result and not result.endswith(" "):
                result += " "
            result += token
            previous_kind = "opening_punctuation"
        else:
            if (
                result
                and previous_kind not in {"opening_quote", "opening_punctuation"}
                and not result.endswith(" ")
            ):
                result += " "
            result += token
            previous_kind = "word"

    return repair_english_spacing(result)


def normalize_english_text(text: str) -> str:
    text = repair_english_spacing(text).casefold()
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"\s*([.,!?;:])\s*", r"\1", text)
    text = re.sub(r"\s*(['\"])\s*", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def fix_sentence_capitalization(text: str) -> str:
    if not text:
        return text

    chars = list(text)
    capitalize_next = True

    for i, ch in enumerate(chars):
        if capitalize_next and ch.isalpha():
            chars[i] = ch.upper()
            capitalize_next = False

        if ch in ".!?":
            capitalize_next = True

    return "".join(chars)


def candidate_preserves_visible_prefix(
    visible_tokens: list[str],
    candidate_tokens: list[str],
) -> bool:
    visible = normalize_english_text(detokenize_english(visible_tokens))
    candidate = normalize_english_text(detokenize_english(candidate_tokens))
    if not visible:
        return True
    return candidate == visible or candidate.startswith(visible + " ") or candidate.startswith(visible)


def begins_like_lowercase_continuation(word: str) -> bool:
    clean = (word or "").lstrip("\"'([{“‘")
    return bool(clean) and clean[0].islower()


def normalized_english_token(token: str) -> str:
    return token.casefold().strip()


def longest_common_prefix_token_count(candidates: list[list[str]]) -> int:
    if not candidates:
        return 0
    limit = min(len(candidate) for candidate in candidates)
    count = 0
    for i in range(limit):
        values = {normalized_english_token(candidate[i]) for candidate in candidates}
        if len(values) != 1:
            break
        count += 1
    return count

def translate_growing_source_with_gpt(
    source_fi: str,
    visible_english: str,
    history_pairs,
    final_source: bool,
) -> dict:
    """
    Translate one complete growing Finnish utterance using the OpenAI API.

    The returned translation must preserve visible_english exactly because
    subtitles already shown to the user cannot be rewritten.
    """

    history_text = "\n".join(
        f"{SOURCE_LANGUAGE.upper()}: {fi}\n{TARGET_LANGUAGE.upper()}: {en}"
        for fi, en in history_pairs[-MAX_CONTEXT_PAIRS:]
    ).strip() or "(none)"

    visible = (visible_english or "").strip()
    final_label = "yes" if final_source else "no"

    instructions = f"""
You translate live, growing {SOURCE_LANGUAGE_NAME} speech into natural {TARGET_LANGUAGE_NAME} subtitles.

The {SOURCE_LANGUAGE_NAME} source may:
- be incomplete;
- contain repetitions, false starts, filler words, or punctuation errors;
- contain probable speech-recognition errors, including technical terminology.

Infer likely meaning from the complete source and recent transcript context.
Prefer natural spoken {TARGET_LANGUAGE_NAME} over word-for-word translation.

Return only the structured translation result.
Do not explain your choices.
Do not repeat previous completed transcript context.
Do not invent facts or an ending not supported by the source.
""".strip()

    input_text = f"""
Previous completed transcript context:
{history_text}

Already visible English prefix:
{visible if visible else "(none)"}

Current complete growing {SOURCE_LANGUAGE_NAME} utterance:
{source_fi}

Is this the final source version? {final_label}

Requirements:
- Translate the entire current {SOURCE_LANGUAGE_NAME} utterance.
- If an already visible English prefix is present, the translation must begin
  with that exact prefix, character for character.
- Continue naturally after the visible prefix.
- Correct obvious ASR-like source-language errors only when the surrounding context
  strongly supports the correction.
- If the source is incomplete, do not force a sentence ending.
- If the source is final, finish the English naturally.
""".strip()

    try:
        response = openai_client.responses.parse(
            model=OPENAI_MODEL,
            reasoning={"effort": "minimal"},
            instructions=instructions,
            input=input_text,
            text_format=TranslationResponse,
            max_output_tokens=220,
        )

        parsed = response.output_parsed

        if parsed is None:
            print("[GPT_PARSE_ERROR] no parsed output")
            return {
                "translation": "",
                "prefix_conflict": False,
                "provider": "openai",
            }

        translation = fix_sentence_capitalization(
            (parsed.translation or "").strip()
        )

        if not translation:
            return {
                "translation": "",
                "prefix_conflict": False,
                "provider": "openai",
            }

        prefix_conflict = bool(
            visible and not translation.startswith(visible)
        )

        if prefix_conflict:
            print("[GPT_VISIBLE_PREFIX_CONFLICT]", translation)

        usage = getattr(response, "usage", None)

        return {
            # Return the candidate even when conflicting. Your bounded
            # prefix-conflict handler must decide what to do with it.
            "translation": translation,
            "prefix_conflict": prefix_conflict,
            "provider": "openai",
            "model": OPENAI_MODEL,
            "input_tokens": (
                getattr(usage, "input_tokens", None)
                if usage is not None else None
            ),
            "output_tokens": (
                getattr(usage, "output_tokens", None)
                if usage is not None else None
            ),
        }

    except Exception as exc:
        print("[GPT_API_ERROR]", type(exc).__name__, str(exc))
        return {
            "translation": "",
            "prefix_conflict": False,
            "provider": "openai",
            "error": str(exc),
        }

def translate_growing_source_with_qwen(
    source_fi: str,
    visible_english: str,
    history_pairs,
    final_source: bool,
) -> dict:
    """
    Translate the complete growing Finnish utterance again.

    Revisions are allowed only in the hidden candidate. If visible_english is
    non-empty, Qwen must preserve it exactly as the beginning of the candidate.
    """
    history_text = "\n".join(
        f"{SOURCE_LANGUAGE.upper()}: {fi}\n{TARGET_LANGUAGE.upper()}: {en}"
        for fi, en in history_pairs[-MAX_CONTEXT_PAIRS:]
    ).strip() or "(none)"

    visible = (visible_english or "").strip()
    final_label = "yes" if final_source else "no"

    system_prompt = (
    f"You translate growing {SOURCE_LANGUAGE_NAME} speech into natural {TARGET_LANGUAGE_NAME} subtitles. "
    "The source input may be incomplete and will be translated again when more words arrive. "
    f"Return one best {TARGET_LANGUAGE_NAME} candidate for the entire {SOURCE_LANGUAGE_NAME} input. "
    "Return valid JSON only."
)

    user_prompt = f"""
Previous completed transcript context:
{history_text}

Already visible {TARGET_LANGUAGE_NAME} prefix that must never change:
{visible if visible else '(none)'}

Current complete growing {SOURCE_LANGUAGE_NAME} utterance:
{source_fi}

Is this the final source version for the utterance? {final_label}

Return valid JSON only:
{{
  "translation": "best natural {TARGET_LANGUAGE_NAME} candidate for the entire {SOURCE_LANGUAGE_NAME} utterance"
}}

Rules:
- Translate the entire Current complete growing {SOURCE_LANGUAGE_NAME} utterance, not only its newest words.
- The source may be incomplete, contain ASR errors, repetitions, or false starts.
- Produce the best natural {TARGET_LANGUAGE_NAME} currently possible.
- Internal revisions are allowed because the candidate is hidden.
- If an Already visible {TARGET_LANGUAGE_NAME} prefix is provided, the translation must begin with that exact text, unchanged.
- Do not repeat previous completed transcript context.
- Do not add commentary, labels, alternatives, or explanations.
- Do not invent an ending when the source is incomplete.
- If the source is final, finish the sentence naturally.
""".strip()

    payload = {
        "model": QWEN_MODEL,
        "stream": False,
        "think": False,
        "format": "json",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "options": {
            "temperature": 0,
            "top_p": 1,
            "num_predict": 220,
            "num_ctx": 3072,
        },
    }

    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            result = json.loads(resp.read().decode("utf-8"))

        content = result.get("message", {}).get("content", "").strip()
        parsed = extract_json_object(content)
        if not parsed:
            print("[qwen parse error]", content)
            return {"translation": ""}

        translation = sanitize_qwen_translation(str(parsed.get("translation", "")))
        if not translation:
            return {"translation": ""}

        if visible and not translation.startswith(visible):
            print("[QWEN_VISIBLE_PREFIX_CONFLICT]", translation)
            return {"translation": "", "prefix_conflict": True}

        return {"translation": translation, "prefix_conflict": False}

    except Exception as e:
        print("[qwen error]", e)
        return {"translation": ""}




def is_compatible_start(previous: str, current: str) -> bool:
    if not previous:
        return False

    if current.startswith(previous):
        return True

    if previous.startswith(current):
        return True

    return False


def should_hold_turn_start(raw_text: str, state: dict) -> bool:
    """
    Require a new utterance start to appear consistently in two Whisper passes.

    Audio activity has already been approved by the adaptive gate before this
    function runs, so there is intentionally no second RMS threshold here.
    """
    clean = normalize_text_for_filter(raw_text)

    if not clean:
        return True

    previous = state.get("last_norm", "")

    if is_compatible_start(previous, clean):
        state["confirm_count"] = state.get("confirm_count", 0) + 1
    else:
        state["last_norm"] = clean
        state["confirm_count"] = 1

    return state["confirm_count"] < 2


def is_translation_busy() -> bool:
    with translation_busy_lock:
        return translation_busy


def set_translation_busy(value: bool):
    global translation_busy
    with translation_busy_lock:
        translation_busy = value


def next_translation_request_id() -> int:
    global translation_request_id
    with translation_busy_lock:
        translation_request_id += 1
        return translation_request_id


def submit_translation_request(request: dict) -> bool:
    """One active Qwen request, no backlog."""
    global translation_busy
    with translation_busy_lock:
        if translation_busy:
            return False
        translation_busy = True
    try:
        translation_request_queue.put_nowait(request)
        return True
    except queue.Full:
        with translation_busy_lock:
            translation_busy = False
        return False


def realtime_translation_worker_loop():
    while True:
        request = translation_request_queue.get()
        started = time.perf_counter()
        result = translate_growing_source_with_gpt(
            source_fi=request["source_fi"],
            visible_english=request["visible_english"],
            history_pairs=request["history_pairs"],
            final_source=request["final_source"],
        )
        translation_result_queue.put({
            **request,
            "qwen_wall_time": time.perf_counter() - started,
            "qwen_result": result,
        })


def start_realtime_translation_worker_thread():
    threading.Thread(target=realtime_translation_worker_loop, daemon=True).start()


def live_processing_loop(model):
    global total_samples_seen

    committed_words: list[str] = []
    last_committed_end_time = 0.0
    last_words: list[dict] = []
    last_window_start_time = 0.0
    silence_started_at = None
    last_processed_sample_count = -1
    last_audio_time_seen = 0.0
    last_source_commit_audio_time = None

    # Adaptive audio-gate state.
    noise_floor_rms = None
    speech_active = False

    # Source cursor for the current growing utterance.
    utterance_start_index = 0
    utterance_open_audio_time = None
    utterance_version = 0
    last_submitted_version = 0
    last_submitted_word_count = 0
    last_submit_wall_time = 0.0
    pending_final_requested = False
    provisional_boundary_end = None
    provisional_boundary_audio_time = None

    # Hidden candidate and append-only visible prefix.
    candidate_history: deque[list[str]] = deque(maxlen=STABILITY_HISTORY)
    visible_tokens: list[str] = []
    visible_english_exact = ""
    latest_candidate_tokens: list[str] = []
    first_visible_audio_time = None
    final_prefix_retry_count = 0

    translation_history: list[tuple[str, str]] = []

    turn_start_gate_active = True
    turn_start_state = {"last_norm": "", "confirm_count": 0}
    active_mode_generation = get_mode_generation()

    def current_source_words() -> list[str]:
        return committed_words[utterance_start_index:]

    def current_source_text() -> str:
        return detokenize(current_source_words())

    def find_first_sentence_end(words: list[str]) -> int | None:
        for i, word in enumerate(words):
            if word.endswith((".", "!", "?")) and not word.endswith("..."):
                return i + 1
        return None

    def visible_text() -> str:
        return visible_english_exact

    def reset_for_next_utterance(consumed_source_words: int):
        nonlocal utterance_start_index, utterance_open_audio_time
        nonlocal utterance_version, last_submitted_version, last_submitted_word_count
        nonlocal last_source_commit_audio_time
        nonlocal pending_final_requested, candidate_history, visible_tokens
        nonlocal visible_english_exact, latest_candidate_tokens
        nonlocal first_visible_audio_time, final_prefix_retry_count
        nonlocal provisional_boundary_end, provisional_boundary_audio_time

        utterance_start_index += consumed_source_words
        utterance_open_audio_time = last_audio_time_seen if current_source_words() else None
        utterance_version += 1
        last_submitted_version = 0
        last_submitted_word_count = 0
        pending_final_requested = False
        last_source_commit_audio_time = None
        provisional_boundary_end = None
        provisional_boundary_audio_time = None
        candidate_history.clear()
        visible_tokens = []
        visible_english_exact = ""
        latest_candidate_tokens = []
        first_visible_audio_time = None
        final_prefix_retry_count = 0

    def submit_latest_snapshot(trigger: str, force_final: bool = False) -> bool:
        nonlocal utterance_open_audio_time, utterance_version
        nonlocal last_submitted_version, last_submitted_word_count
        nonlocal last_submit_wall_time, pending_final_requested
        nonlocal provisional_boundary_end, provisional_boundary_audio_time

        if is_translation_busy():
            return False

        words = current_source_words()
        if not words:
            return False

        sentence_end = find_first_sentence_end(words)
        boundary_flush = False

        # PERIOD FAST PATH:
        # A completed period-ended sentence is immediately treated as final.
        # It gets one final GPT translation and bypasses common-prefix comparison.
        # We intentionally do not wait for the next Finnish word here.
        if sentence_end is not None:
            boundary_word = words[sentence_end - 1]
            boundary_flush = boundary_word.endswith(".") and not boundary_word.endswith("...")

        # Keep the older continuation guard for ? and ! boundaries, where ASR can
        # more easily insert unstable punctuation. Silence finalization still uses
        # force_final=True.
        if sentence_end is not None and not force_final and not boundary_flush:
            if len(words) <= sentence_end:
                provisional_boundary_end = sentence_end
                provisional_boundary_audio_time = last_audio_time_seen
                return False

            next_word = words[sentence_end]
            if begins_like_lowercase_continuation(next_word):
                absolute_end = utterance_start_index + sentence_end - 1
                committed_words[absolute_end] = committed_words[absolute_end].rstrip(".!?")
                print("[PROVISIONAL_BOUNDARY_CANCELLED_LOWERCASE]", next_word)
                append_test_log(
                    "PROVISIONAL_BOUNDARY_CANCELLED",
                    reason="lowercase_continuation",
                    next_word=next_word,
                    source_fi=detokenize(words),
                )
                provisional_boundary_end = None
                provisional_boundary_audio_time = None
                words = current_source_words()
                sentence_end = find_first_sentence_end(words)
            else:
                provisional_boundary_end = sentence_end
                provisional_boundary_audio_time = last_audio_time_seen

        final_source = force_final or sentence_end is not None
        snapshot_words = words[:sentence_end] if sentence_end is not None else list(words)
        source_fi = detokenize(snapshot_words)

        if not source_fi:
            return False

        now_wall = time.monotonic()
        new_words_since_submit = len(snapshot_words) - last_submitted_word_count
        enough_words = new_words_since_submit >= RETRANSLATE_AFTER_NEW_WORDS
        enough_time = now_wall - last_submit_wall_time >= MIN_RETRANSLATE_INTERVAL_SEC

        if not final_source and not (enough_words and enough_time):
            return False

        if final_source and pending_final_requested:
            return False

        utterance_version += 1
        request_id = next_translation_request_id()
        source_age = 0.0
        if utterance_open_audio_time is not None:
            source_age = max(0.0, last_audio_time_seen - utterance_open_audio_time)

        request = {
            "id": request_id,
            "utterance_version": utterance_version,
            "source_fi": source_fi,
            "source_word_count": len(snapshot_words),
            "visible_english": visible_text(),
            "history_pairs": list(translation_history),
            "final_source": final_source,
            "boundary_flush": boundary_flush,
            "source_age": source_age,
            "created_audio_time": last_audio_time_seen,
            "trigger": trigger,
            "mode_generation": get_mode_generation(),
        }

        if not submit_translation_request(request):
            return False

        last_submitted_version = utterance_version
        last_submitted_word_count = len(snapshot_words)
        last_submit_wall_time = now_wall
        if final_source:
            pending_final_requested = True

        append_test_log(
            "GROWING_QWEN_SUBMIT",
            request_id=request_id,
            utterance_version=utterance_version,
            trigger=trigger,
            final_source=final_source,
            boundary_flush=boundary_flush,
            source_word_count=len(snapshot_words),
            source_age=f"{source_age:.2f}",
            source_fi=source_fi,
            visible_english=visible_text(),
        )
        print(f"[GROWING_SUBMIT] id={request_id} final={final_source} words={len(snapshot_words)}")
        print("[GROWING_SOURCE]", source_fi)
        return True

    def commit_stable_prefix(
        candidate_text: str,
        candidate_tokens: list[str],
        candidate_spans,
        final_source: bool,
        result: dict,
    ):
        nonlocal latest_candidate_tokens, first_visible_audio_time
        nonlocal visible_tokens, visible_english_exact
        nonlocal candidate_history, translation_history
        nonlocal pending_final_requested

        if visible_english_exact and not candidate_text.startswith(visible_english_exact):
            nonlocal final_prefix_retry_count
            visible_now = visible_text()
            candidate_now = candidate_text
            print("[PREFIX_CONFLICT_CURRENT_VISIBLE]")
            append_test_log(
                "PREFIX_CONFLICT",
                request_id=result.get("id"),
                final_source=final_source,
                boundary_flush=result.get("boundary_flush", False),
                visible_en=visible_now,
                candidate_en=candidate_now,
                retry_count=final_prefix_retry_count,
            )

            # A period boundary is definitive for this low-latency mode. Replace
            # the provisional subtitle with the one-shot final translation and do
            # not issue another GPT request merely to preserve the old prefix.
            if final_source and result.get("boundary_flush", False):
                final_fi = result["source_fi"]
                final_en = candidate_now
                visible_tokens = list(candidate_tokens)
                visible_english_exact = candidate_now
                if first_visible_audio_time is None:
                    first_visible_audio_time = last_audio_time_seen
                send_subtitles_to_ui(final_en)
                send_bilinguala_to_ui(final_fi, final_en)
                append_test_log(
                    "PERIOD_ONE_SHOT_FLUSH",
                    request_id=result.get("id"),
                    fi=final_fi,
                    en=final_en,
                    replaced_provisional=True,
                    qwen_wall_time=f"{result.get('qwen_wall_time', 0.0):.2f}",
                )
                translation_history.append((final_fi, final_en))
                translation_history = translation_history[-MAX_CONTEXT_PAIRS:]
                reset_for_next_utterance(result["source_word_count"])
                submit_latest_snapshot("after_period_one_shot_flush")
                return

            if final_source and final_prefix_retry_count < MAX_FINAL_PREFIX_RETRIES:
                final_prefix_retry_count += 1
                pending_final_requested = False
                submit_latest_snapshot("retry_final_prefix_conflict", force_final=True)
                return

            if final_source:
                # Never loop forever. Preserve immutable visible text and finish safely.
                append_test_log(
                    "PREFIX_CONFLICT_ABORTED",
                    request_id=result.get("id"),
                    visible_en=visible_now,
                    candidate_en=candidate_now,
                )
                final_fi = result["source_fi"]
                final_en = visible_now or candidate_now
                send_bilinguala_to_ui(final_fi, final_en)
                translation_history.append((final_fi, final_en))
                translation_history = translation_history[-MAX_CONTEXT_PAIRS:]
                reset_for_next_utterance(result["source_word_count"])
                submit_latest_snapshot("after_conflict_abort")
            return

        latest_candidate_tokens = candidate_tokens
        candidate_history.append(candidate_tokens)

        visible_count = len(visible_tokens)
        commit_upto = visible_count

        if final_source:
            commit_upto = len(candidate_tokens)
        elif len(candidate_history) >= STABILITY_HISTORY:
            common_count = longest_common_prefix_token_count(list(candidate_history))
            commit_upto = max(visible_count, common_count - SAFETY_TAIL_WORDS)

        # Never commit punctuation-only or tiny flickering increments.
        proposed_new = candidate_tokens[visible_count:commit_upto]
        lexical_new = [t for t in proposed_new if re.search(r"\w", t)]
        if not final_source and len(lexical_new) < MIN_VISIBLE_COMMIT_WORDS:
            commit_upto = visible_count
            proposed_new = []

        # Smooth growing output: cap ONLY non-final commits to a small number
        # of new lexical words. Final flushes remain uncapped.
        if not final_source and commit_upto > visible_count:
            lexical_seen = 0
            capped_upto = visible_count

            for token_index in range(visible_count, commit_upto):
                if re.search(r"\w", candidate_tokens[token_index]):
                    if lexical_seen >= MAX_VISIBLE_WORDS_PER_COMMIT:
                        break
                    lexical_seen += 1

                capped_upto = token_index + 1

            commit_upto = capped_upto

        if commit_upto > visible_count:
            new_tokens = candidate_tokens[visible_count:commit_upto]

            appended = exact_token_slice(
                candidate_text,
                candidate_spans,
                visible_count,
                commit_upto,
            )

            visible_tokens.extend(new_tokens)
            visible_english_exact += appended
            full_visible = visible_english_exact

            if first_visible_audio_time is None:
                first_visible_audio_time = last_audio_time_seen

            print("[STABLE_PREFIX_APPEND]", appended)
            print("[VISIBLE_EN]", full_visible)
            send_translation_to_ui(appended)
            send_subtitles_to_ui(full_visible)

            append_test_log(
                "STABLE_PREFIX_COMMIT",
                request_id=result.get("id"),
                final_source=final_source,
                appended_en=appended,
                visible_en=full_visible,
                candidate_en=candidate_text,
                committed_token_count=len(visible_tokens),
                source_age=f"{result.get('source_age', 0.0):.2f}",
                qwen_wall_time=f"{result.get('qwen_wall_time', 0.0):.2f}",
            )

        if final_source:
            final_en = candidate_text
            final_fi = result["source_fi"]
            send_bilinguala_to_ui(final_fi, final_en)
            append_test_log(
                "GROWING_UTTERANCE_FINAL",
                request_id=result.get("id"),
                fi=final_fi,
                en=final_en,
                utterance_started_audio_time=utterance_open_audio_time,
                first_visible_audio_time=first_visible_audio_time,
                source_finished_audio_time=result.get("created_audio_time"),
                final_audio_time=last_audio_time_seen,
                first_visible_delay=(
                    None if first_visible_audio_time is None or utterance_open_audio_time is None
                    else f"{first_visible_audio_time - utterance_open_audio_time:.2f}"
                ),
                final_visible_delay=(
                    None if utterance_open_audio_time is None
                    else f"{last_audio_time_seen - utterance_open_audio_time:.2f}"
                ),
                post_speech_completion_lag=f"{max(0.0, last_audio_time_seen - result.get('created_audio_time', last_audio_time_seen)):.2f}",
                source_age=f"{result.get('source_age', 0.0):.2f}",
                qwen_wall_time=f"{result.get('qwen_wall_time', 0.0):.2f}",
                visible_rewrites=0,
            )
            translation_history.append((final_fi, final_en))
            translation_history = translation_history[-MAX_CONTEXT_PAIRS:]
            reset_for_next_utterance(result["source_word_count"])
            submit_latest_snapshot("after_final_result")
        else:
            # While Qwen was working, newer source may have arrived. Submit only newest snapshot.
            submit_latest_snapshot("after_growing_result")

    def apply_translation_result(result: dict):
        nonlocal pending_final_requested

        if result.get("mode_generation") != get_mode_generation():
            print(
                f"[DISCARD_STALE_MODE_RESULT] request_generation="
                f"{result.get('mode_generation')} current={get_mode_generation()}",
                flush=True,
            )
            return

        set_translation_busy(False)

        translation = result.get("qwen_result", {}).get("translation", "")
        qwen_wall = result.get("qwen_wall_time", 0.0)
        print(f"[GROWING_RESULT] id={result.get('id')} qwen={qwen_wall:.2f}s")
        print("[HIDDEN_CANDIDATE]", translation)

        append_test_log(
            "GROWING_QWEN_RESULT",
            request_id=result.get("id"),
            utterance_version=result.get("utterance_version"),
            final_source=result.get("final_source"),
            boundary_flush=result.get("boundary_flush", False),
            source_fi=result.get("source_fi"),
            candidate_en=translation,
            visible_english=result.get("visible_english"),
            qwen_wall_time=f"{qwen_wall:.2f}",
            source_age=f"{result.get('source_age', 0.0):.2f}",
        )

        if not translation:
            if result.get("final_source"):
                pending_final_requested = False
            submit_latest_snapshot("after_empty_result", force_final=result.get("final_source", False))
            return

        tokens, token_spans = tokenize_english_with_spans(translation)
        requested_visible_text = result.get("visible_english", "")
        if requested_visible_text and not translation.startswith(requested_visible_text):
            print("[DISCARD_PREFIX_CONFLICT]")
            if result.get("final_source"):
                pending_final_requested = False
            # Let commit_stable_prefix apply the bounded final-conflict policy.
            commit_stable_prefix(
                translation,
                tokens,
                token_spans,
                result.get("final_source", False),
                result,
            )
            return

        # Ignore stale non-final snapshots only when a final sentence is now ready.
        current_words = current_source_words()
        if not result.get("final_source") and find_first_sentence_end(current_words) is not None:
            print("[DISCARD_STALE_NONFINAL_FOR_READY_FINAL]")
            submit_latest_snapshot("final_after_stale_nonfinal", force_final=True)
            return

        commit_stable_prefix(
            translation,
            tokens,
            token_spans,
            result.get("final_source", False),
            result,
        )

    print("\n[start GROWING-SOURCE hidden-revision test]")
    print(
        f"Open the browser UI and speak {SOURCE_LANGUAGE_NAME}. "
        f"Translating {SOURCE_LANGUAGE_NAME} → {TARGET_LANGUAGE_NAME}. "
        f"Press Ctrl+C to stop.\n"
    )

    def maybe_force_source_idle_final(
        current_audio_time: float,
        silero_currently_has_speech: bool,
    ) -> bool:
        nonlocal last_committed_end_time
        nonlocal pending_final_requested

        if (
            not current_source_words()
            or last_source_commit_audio_time is None
            or is_translation_busy()
            or pending_final_requested
        ):
            return False

        source_idle_age = current_audio_time - last_source_commit_audio_time

        required_idle = (
            SOURCE_IDLE_WHILE_SPEECH_SEC
            if silero_currently_has_speech
            else SOURCE_IDLE_FINALIZE_SEC
        )

        if source_idle_age < required_idle:
            return False

        print(
            "[SOURCE_IDLE_FINAL_FLUSH] "
            f"idle={source_idle_age:.2f}s "
            f"silero_speech={silero_currently_has_speech} "
            f"pending_fi={current_source_text()}",
            flush=True,
        )

        # last_words has already passed the hallucination-tail filter.
        if last_words:
            tail_words, last_committed_end_time = commit_ready_asr_words(
                words=last_words,
                window_start_time=last_window_start_time,
                current_audio_time=current_audio_time,
                last_committed_end_time=last_committed_end_time,
                committed_words=committed_words,
                force_final=True,
            )

            if tail_words:
                print(
                    "[ASR_SOURCE_IDLE_TAIL_FLUSH]",
                    detokenize(tail_words),
                    flush=True,
                )
                append_test_log(
                    "ASR_SOURCE_IDLE_TAIL_FLUSH",
                    new_fi=detokenize(tail_words),
                    full_committed=detokenize(committed_words),
                    pending_fi=current_source_text(),
                    current_audio_time=f"{current_audio_time:.2f}",
                )

        append_test_log(
            "SOURCE_IDLE_FINAL_FLUSH",
            idle_sec=f"{source_idle_age:.2f}",
            silero_speech=silero_currently_has_speech,
            pending_fi=current_source_text(),
            current_audio_time=f"{current_audio_time:.2f}",
        )

        submit_latest_snapshot(
            "source_idle_final_flush",
            force_final=True,
        )
        return True

    while True:
        time.sleep(STEP_SEC)

        current_generation = get_mode_generation()
        if current_generation != active_mode_generation:
            # Direction changed without restarting the process/model. Start a clean
            # utterance so words/history from the old language cannot leak across.
            committed_words.clear()
            last_committed_end_time = 0.0
            last_words = []
            last_window_start_time = 0.0
            silence_started_at = None
            last_processed_sample_count = -1
            last_audio_time_seen = 0.0
            last_source_commit_audio_time = None
            noise_floor_rms = None
            speech_active = False
            utterance_start_index = 0
            utterance_open_audio_time = None
            utterance_version = 0
            last_submitted_version = 0
            last_submitted_word_count = 0
            last_submit_wall_time = 0.0
            pending_final_requested = False
            provisional_boundary_end = None
            provisional_boundary_audio_time = None
            candidate_history.clear()
            visible_tokens = []
            visible_english_exact = ""
            latest_candidate_tokens = []
            first_visible_audio_time = None
            final_prefix_retry_count = 0
            translation_history = []
            turn_start_gate_active = True
            turn_start_state = {"last_norm": "", "confirm_count": 0}
            active_mode_generation = current_generation
            print(
                f"[LIVE_MODE_READY] {SOURCE_LANGUAGE_NAME} → {TARGET_LANGUAGE_NAME}",
                flush=True,
            )

        while True:
            try:
                result = translation_result_queue.get_nowait()
            except queue.Empty:
                break
            apply_translation_result(result)

        # Keep non-final growing translation moving. Final source-idle
        # decisions are made only AFTER the newest audio has been inspected.
        if current_source_words() and not is_translation_busy():
            submit_latest_snapshot("idle_drain")

        with audio_lock:
            if not audio_chunks:
                continue
            sample_count = total_samples_seen
            audio_buffer = np.concatenate(list(audio_chunks))
            current_audio_time = sample_count / 16000.0
            last_audio_time_seen = current_audio_time

        if sample_count == last_processed_sample_count:
            continue
        last_processed_sample_count = sample_count

        if len(audio_buffer) < 16000:
            continue

        audio_window = audio_buffer[-int(WINDOW_SEC * 16000):]
        recent_audio = audio_buffer[-int(RECENT_AUDIO_SEC * 16000):]

        recent_rms = audio_rms(recent_audio)
        window_rms = audio_rms(audio_window)

        # ---------------------------------------------------------
        # ADAPTIVE ROOM-NOISE ESTIMATION
        # ---------------------------------------------------------
        # Use the quieter short frames in the existing rolling window as the
        # background estimate. This measurement never changes the audio itself.
        noise_candidate = estimate_noise_floor(audio_window)

        if noise_floor_rms is None:
            noise_floor_rms = noise_candidate
        else:
            if noise_candidate < noise_floor_rms:
                # Room became quieter: follow it reasonably quickly.
                alpha = NOISE_SMOOTH_DOWN
            elif speech_active:
                # Do not let the speaker's voice quickly become "background".
                alpha = NOISE_SMOOTH_UP_SPEECH
            else:
                # Background genuinely became louder while idle.
                alpha = NOISE_SMOOTH_UP_IDLE

            noise_floor_rms = (
                (1.0 - alpha) * noise_floor_rms
                + alpha * noise_candidate
            )

        # ---------------------------------------------------------
        # HYSTERESIS
        # ---------------------------------------------------------
        # Starting a new speech region requires a stronger signal than
        # continuing an already-active region.
        speech_start_threshold = max(
            MIN_SPEECH_START_RMS,
            noise_floor_rms * SPEECH_START_NOISE_RATIO,
        )

        speech_continue_threshold = max(
            MIN_SPEECH_CONTINUE_RMS,
            noise_floor_rms * SPEECH_CONTINUE_NOISE_RATIO,
        )

        current_threshold = (
            speech_continue_threshold
            if speech_active
            else speech_start_threshold
        )

        above_threshold = recent_rms >= current_threshold

        print(
            f"[AUDIO_GATE] "
            f"recent={recent_rms:.5f} "
            f"window={window_rms:.5f} "
            f"noise={noise_floor_rms:.5f} "
            f"start={speech_start_threshold:.5f} "
            f"continue={speech_continue_threshold:.5f} "
            f"active={speech_active}"
        )

        append_audio_gate_log(
            audio_time_s=current_audio_time,
            recent_rms=recent_rms,
            window_rms=window_rms,
            noise_floor_rms=noise_floor_rms,
            speech_start_threshold=speech_start_threshold,
            speech_continue_threshold=speech_continue_threshold,
            speech_active_before=speech_active,
            above_threshold=above_threshold,
        )

        # ---------------------------------------------------------
        # SPEECH / SILENCE DECISION
        # ---------------------------------------------------------
        if above_threshold:
            speech_active = True
            silence_started_at = None
        else:
            if silence_started_at is None:
                silence_started_at = current_audio_time

            silence_duration = current_audio_time - silence_started_at

            # Short drops below the continuation threshold are allowed while
            # speech is active. This protects quiet syllables and word endings.
            if speech_active and silence_duration < SPEECH_RELEASE_SEC:
                pass
            else:
                speech_active = False

                if silence_duration >= FINAL_SILENCE_FLUSH_SEC and last_words:
                    new_words, last_committed_end_time = commit_ready_asr_words(
                        words=last_words,
                        window_start_time=last_window_start_time,
                        current_audio_time=current_audio_time,
                        last_committed_end_time=last_committed_end_time,
                        committed_words=committed_words,
                        force_final=True,
                    )

                    if new_words:
                        if utterance_open_audio_time is None:
                            utterance_open_audio_time = current_audio_time

                        append_test_log(
                            "ASR_FINAL_FLUSH",
                            new_fi=detokenize(new_words),
                            full_committed=detokenize(committed_words),
                            pending_fi=current_source_text(),
                            current_audio_time=f"{current_audio_time:.2f}",
                        )

                    submit_latest_snapshot(
                        "final_silence_flush",
                        force_final=True,
                    )

                continue

        # ---------------------------------------------------------
        # SECOND-STAGE SPEECH PRESENCE CHECK (SILERO)
        # ---------------------------------------------------------
        # Check only recent audio. Do NOT feed Silero-trimmed audio to Whisper.
        silero_audio = audio_buffer[
            -int(SILERO_CHECK_SEC * 16000):
        ]

        (
            silero_has_speech,
            silero_speech_ms,
            silero_chunks,
        ) = detect_recent_human_speech(silero_audio)

        print(
            "[SILERO_GATE] "
            f"speech={silero_has_speech} "
            f"speech_ms={silero_speech_ms:.0f} "
            f"chunks={len(silero_chunks)}",
            flush=True,
        )

        if not silero_has_speech:
            # RMS can stay high on music, fans, room noise, etc.
            maybe_force_source_idle_final(
                current_audio_time,
                silero_currently_has_speech=False,
            )
            continue

        window_start_time = max(0.0, current_audio_time - len(audio_window) / 16000.0)
        raw_text, words = transcribe_window(model, audio_window)

        pre_commit_idle_age = (
            None
            if last_source_commit_audio_time is None
            else current_audio_time - last_source_commit_audio_time
        )

        words = strip_known_hallucination_tail(
            words,
            pre_commit_idle_age,
        )

        # Save only the sanitized tail. A later force-final cannot resurrect
        # a phantom word that was already removed here.
        last_words = words
        last_window_start_time = window_start_time

        print("\n---")
        print(f"[time] {current_audio_time:.1f}s")
        print("[raw window]", raw_text)

        if not raw_text or is_repetition_hallucination(raw_text):
            continue

        if (
            (
                is_common_silence_hallucination(raw_text)
                or is_end_hallucination(raw_text)
            )
            and silero_speech_ms < KNOWN_HALLUCINATION_MIN_SPEECH_MS
        ):
            print(
                "[KNOWN_SILENCE_HALLUCINATION_REJECT] "
                f"speech_ms={silero_speech_ms:.0f} "
                f"text={raw_text}",
                flush=True,
            )
            continue

        if (
            not committed_words
            and current_audio_time <= STARTUP_GREETING_GUARD_SEC
            and is_common_silence_hallucination(raw_text)
        ):
            continue
        if turn_start_gate_active:
            if should_hold_turn_start(raw_text, turn_start_state):
                print("[TURN_START_GATE] holding unstable start:", raw_text)
                continue
            turn_start_gate_active = False

        new_words, last_committed_end_time = commit_ready_asr_words(
            words=words,
            window_start_time=window_start_time,
            current_audio_time=current_audio_time,
            last_committed_end_time=last_committed_end_time,
            committed_words=committed_words,
            force_final=False,
        )

        punct_changed = patch_pending_punctuation_from_raw(
            committed_words,
            utterance_start_index,
            raw_text,
        )

        if new_words or punct_changed:
            last_source_commit_audio_time = current_audio_time

            if utterance_open_audio_time is None and current_source_words():
                utterance_open_audio_time = current_audio_time
            print("[ASR_COMMIT]", detokenize(new_words))
            print("[GROWING_PENDING_FI]", current_source_text())
            append_test_log(
                "ASR_COMMIT",
                new_fi=detokenize(new_words),
                full_committed=detokenize(committed_words),
                pending_fi=current_source_text(),
                current_audio_time=f"{current_audio_time:.2f}",
            )
            submit_latest_snapshot("asr_commit")
        else:
            # Whisper got the newest speech-like audio first. Only if it still
            # produced no new source do we allow the longer 3 s fallback.
            maybe_force_source_idle_final(
                current_audio_time,
                silero_currently_has_speech=True,
            )


async def main_async():
    init_test_run_folder()
    print("[model] loading Faster-Whisper:", MODEL_NAME)

    model = WhisperModel(
        MODEL_NAME,
        device="cuda",
        compute_type="float16",
    )

    print("[gpt warmup]")
    warmup_started = time.perf_counter()

    warmup_result = translate_growing_source_with_gpt(
        source_fi="Hei.",
        visible_english="",
        history_pairs=[],
        final_source=True,
    )

    print(
        "[gpt warmup done]",
        f"{time.perf_counter() - warmup_started:.2f}s",
        warmup_result,
    )
    start_realtime_translation_worker_thread()
    print("[qwen async worker] started")

    # Start existing browser subtitle UI websocket.
    # This should open ws://0.0.0.0:8899
    start_translation_ws_thread()
    print("[ui] translation websocket started on port 8899")

    # Start browser microphone websocket servers.
    # Browser sends mic audio to 8888 and may connect control to 6006.
    await start_browser_audio_servers()

    # Run the blocking Faster-Whisper/Qwen processing loop in a background thread
    # so the websocket server can continue receiving browser audio.
    processing_task = asyncio.create_task(
        asyncio.to_thread(live_processing_loop, model)
    )

    def log_processing_task_result(task):
        try:
            task.result()
        except asyncio.CancelledError:
            pass
        except Exception:
            import traceback
            print("[PROCESSING_TASK_CRASHED]", flush=True)
            traceback.print_exc()

    processing_task.add_done_callback(log_processing_task_result)

    try:
        await asyncio.Future()
    finally:
        processing_task.cancel()
        finalize_test_recording("backend_shutdown")

# UI
# =========================
# Minimal browser subtitle UI websocket
# =========================

ENABLE_UI = True
# TRANSLATION_MODE is defined above from controller environment.

TRANSLATION_PORT = 8899

translation_clients = set()
translation_loop = None

def estimate_subtitle_duration(text: str) -> float:
    chars = len(text.replace("\n", " "))
    duration = chars / 16.0
    return max(1.4, min(5.5, duration))


async def translation_handler(websocket):
    print("[translator websocket] UI client connected", flush=True)
    translation_clients.add(websocket)

    try:
        # Initial handshake so browser knows this is really our 8899 server.
        await websocket.send(json.dumps({
            "type": "hello",
            "channel": "translation",
            "server_time": time.time(),
        }))

        async for raw_message in websocket:
            try:
                message = json.loads(raw_message)
            except (json.JSONDecodeError, TypeError):
                continue

            if message.get("type") == "ping":
                await websocket.send(json.dumps({
                    "type": "pong",
                    "timestamp": message.get("timestamp"),
                    "server_time": time.time(),
                }))

    except websockets.exceptions.ConnectionClosed:
        pass

    finally:
        translation_clients.discard(websocket)
        print("[translator websocket] UI client disconnected", flush=True)


async def translation_ws_server():
    async with websockets.serve(
        translation_handler,
        "0.0.0.0",
        TRANSLATION_PORT,
    ):
        print(
            f"[translator websocket] Started on ws://0.0.0.0:{TRANSLATION_PORT}",
            flush=True,
        )
        await asyncio.Future()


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
        "text": text,
    })


def send_translation_to_ui(text):
    if not ENABLE_UI:
        return

    if translation_loop is None:
        print("[translator websocket] Loop not ready", flush=True)
        return

    asyncio.run_coroutine_threadsafe(
        _broadcast_translation(text),
        translation_loop,
    )


def send_bilinguala_to_ui(source_text: str, target_text: str):
    if not ENABLE_UI:
        return
    if translation_loop is None:
        print("[translator websocket] Loop not ready", flush=True)
        return

    payload = {
        "type": "bilingual",
        "source": SOURCE_LANGUAGE,
        "source_language": SOURCE_LANGUAGE,
        "target_language": TARGET_LANGUAGE,
        "source_text": source_text,
        "translation": target_text,
        "fi": source_text if SOURCE_LANGUAGE == "fi" else target_text,
        "en": source_text if SOURCE_LANGUAGE == "en" else target_text,
    }

    asyncio.run_coroutine_threadsafe(
        _broadcast_message(payload),
        translation_loop,
    )


def send_subtitles_to_ui(text):
    if not ENABLE_UI:
        return

    if translation_loop is None:
        print("[subtitle] Loop not ready", flush=True)
        return

    duration = estimate_subtitle_duration(text)

    asyncio.run_coroutine_threadsafe(
        _broadcast_message({
            "type": "subtitle",
            "text": text,
            "duration": duration,
        }),
        translation_loop,
    )

    print(
        f"[subtitle] Sent for {duration:.2f}s: {text}",
        flush=True,
    )

def main():
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        print("\n[stop] browser live test stopped")

if __name__ == "__main__":
    main()
