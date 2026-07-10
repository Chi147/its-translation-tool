import time
import re
from pathlib import Path
from datetime import datetime
import numpy as np
from faster_whisper import WhisperModel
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

# User-selected domain tags.
# These are lightweight prompt hints, not glossary term lists.
# They can be controlled from the UI later, but this test uses defaults.
ENABLE_DOMAIN_TAG_PROMPT = True
DEFAULT_DOMAIN_TAG_IDS = ["machine_vision", "manufacturing"]

DOMAIN_TAGS = {
    "general": {
        "name": "General",
        "description": "General spoken Finnish. No special technical domain should be assumed.",
    },
    "machine_vision": {
        "name": "Machine vision",
        "description": "Industrial camera systems, image sensors, optics, illumination, area-scan and line-scan cameras, inspection, and image acquisition.",
    },
    "manufacturing": {
        "name": "Manufacturing",
        "description": "Production lines, industrial processes, automation, inspection, conveyors, parts, machines, and factory context.",
    },
    "robotics": {
        "name": "Robotics",
        "description": "Robots, robot arms, sensors, actuators, kinematics, automation, control, and industrial robotics.",
    },
    "ai_ml": {
        "name": "AI / Machine learning",
        "description": "Machine learning, neural networks, training data, inference, classification, regression, models, and computer vision.",
    },
    "generative_ai": {
        "name": "Generative AI",
        "description": "Large language models, prompts, embeddings, RAG, fine-tuning, tokens, and generative AI systems.",
    },
    "cybersecurity": {
        "name": "Cybersecurity",
        "description": "Security, digital resilience, incidents, vulnerabilities, threats, authentication, privacy, and risk management.",
    },
    "public_administration": {
        "name": "Public administration",
        "description": "Government, municipalities, public services, regulations, projects, funding, and official administration.",
    },
    "education": {
        "name": "Education",
        "description": "Students, learning, teaching, courses, degrees, universities, vocational education, and training.",
    },
}

selected_domain_tag_lock = threading.Lock()
selected_domain_tag_ids = list(DEFAULT_DOMAIN_TAG_IDS)


MODEL_NAME = "large-v3"
LANGUAGE = "fi"

STEP_SEC = 0.25          # realtime mode: ask Whisper often
WINDOW_SEC = 5.0        # shorter window for lower latency
SAFETY_DELAY = 0.9     # realtime mode: lower stability delay

OLLAMA_URL = "http://localhost:11434/api/chat"
QWEN_MODEL = "qwen3.6:27b"
MAX_CONTEXT_PAIRS = 4

SUBTITLE_MAX_CHARS = 84

# Term memory is disabled for this test. Keep the helpers, but do not ask
# Qwen to return terms while TERM_OUTPUT_MAX is 0.
TERM_MEMORY_MAX = 8
TERM_OUTPUT_MAX = 0

# Medium committed chunks for Qwen.
QWEN_MIN_CONTEXT_WORDS = 10
QWEN_TARGET_CONTEXT_WORDS = 16
QWEN_MAX_CONTEXT_WORDS = 32
QWEN_MAX_WAIT_SEC = 2.0

# Catch-up batching if Qwen falls behind.
QWEN_CATCHUP_AGE_SEC = 6.0
QWEN_CATCHUP_WORDS = 24

# These are different concepts:
# - CONSUME_LOOKAHEAD_WORDS protects against consuming unstable ASR tails.
# - QWEN_LOOKAHEAD_WORDS is extra Finnish context shown to Qwen, but not translated.
CONSUME_LOOKAHEAD_WORDS = 1
QWEN_LOOKAHEAD_WORDS = 0

RECENT_AUDIO_SEC = 0.75
MIN_RECENT_AUDIO_RMS = 0.008
STARTUP_GREETING_GUARD_SEC = 10.0

ASR_COMMIT_DELAY_SEC = 0.8
ASR_UNSTABLE_TAIL_WORDS = 1
ASR_OVERLAP_MAX_WORDS = 8
FINAL_SILENCE_FLUSH_SEC = 1.2
COMMIT_TIMESTAMP_TOLERANCE_SEC = 0.03

STARTUP_QWEN_MIN_CONTEXT_WORDS = 6
STARTUP_QWEN_MAX_WAIT_SEC = 3.0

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
RUN_LOG_LOCK = threading.Lock()


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def init_test_run_folder():
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "script": str(SCRIPT_PATH),
        "run_name": RUN_NAME,
        "model_name": MODEL_NAME,
        "language": LANGUAGE,
        "qwen_model": QWEN_MODEL,
        "step_sec": STEP_SEC,
        "window_sec": WINDOW_SEC,
        "safety_delay_sec": SAFETY_DELAY,
        "asr_commit_delay_sec": ASR_COMMIT_DELAY_SEC,
        "asr_unstable_tail_words": ASR_UNSTABLE_TAIL_WORDS,
        "qwen_min_context_words": QWEN_MIN_CONTEXT_WORDS,
        "qwen_max_context_words": QWEN_MAX_CONTEXT_WORDS,
        "qwen_max_wait_sec": QWEN_MAX_WAIT_SEC,
        "qwen_lookahead_words": QWEN_LOOKAHEAD_WORDS,
        "subtitle_max_chars": SUBTITLE_MAX_CHARS,
        "auto_glossary_enabled": ENABLE_AUTO_GLOSSARY,
        "glossary_build_every_accepted": GLOSSARY_BUILD_EVERY_ACCEPTED,
        "glossary_min_confidence": GLOSSARY_MIN_CONFIDENCE,
        "domain_glossaries_enabled": ENABLE_DOMAIN_GLOSSARIES,
        "domain_glossary_dir": str(GLOSSARY_DIR),
        "domain_glossary_min_score": DOMAIN_GLOSSARY_MIN_SCORE,
        "domain_glossary_max_active": DOMAIN_GLOSSARY_MAX_ACTIVE,
        "domain_tag_prompt_enabled": ENABLE_DOMAIN_TAG_PROMPT,
        "default_domain_tag_ids": DEFAULT_DOMAIN_TAG_IDS,
        "available_domain_tags": sorted(DOMAIN_TAGS.keys()),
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



def get_selected_domain_tag_ids() -> list[str]:
    with selected_domain_tag_lock:
        return list(selected_domain_tag_ids)


def set_selected_domain_tag_ids(tag_ids) -> list[str]:
    """
    Update selected domain tags.

    Unknown tags are ignored. If the resulting list is empty, use ["general"].
    """
    global selected_domain_tag_ids

    if not isinstance(tag_ids, list):
        tag_ids = []

    clean_ids = []

    for tag_id in tag_ids:
        tag_id = str(tag_id).strip()

        if tag_id in DOMAIN_TAGS and tag_id not in clean_ids:
            clean_ids.append(tag_id)

    if not clean_ids:
        clean_ids = ["general"]

    with selected_domain_tag_lock:
        selected_domain_tag_ids = clean_ids

    print(f"[SELECTED_DOMAIN_TAGS] {clean_ids}", flush=True)

    return clean_ids


def format_selected_domain_tags(tag_ids: list[str]) -> str:
    """
    Format selected domain tags as compact Qwen instructions.

    This is intentionally small: it gives Qwen domain context without injecting
    a long glossary list into every realtime translation request.
    """
    if not ENABLE_DOMAIN_TAG_PROMPT:
        return "(domain tag prompt disabled)"

    if not tag_ids:
        return "(none selected)"

    lines = []

    for tag_id in tag_ids:
        tag = DOMAIN_TAGS.get(tag_id)

        if not tag:
            continue

        name = tag.get("name", tag_id)
        description = tag.get("description", "")

        if description:
            lines.append(f"- {name}: {description}")
        else:
            lines.append(f"- {name}")

    return "\n".join(lines) if lines else "(none selected)"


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
    Store it as float32 in a rolling buffer for Faster-Whisper.
    """
    global total_samples_seen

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
        print("[browser audio] Data client disconnected", flush=True)


async def browser_control_handler(websocket):
    print("[browser control] Control client connected", flush=True)

    try:
        async for message in websocket:
            print("[browser control]", message, flush=True)

            response = {
                "status": "success",
                "message": "accepted by Faster-Whisper live server",
            }

            try:
                payload = json.loads(message)

                message_type = payload.get("type") or payload.get("action")

                if message_type in {"set_domain_tags", "domain_tags"}:
                    updated_tags = set_selected_domain_tag_ids(
                        payload.get("domain_tag_ids", payload.get("tags", []))
                    )

                    response = {
                        "status": "success",
                        "message": "domain tags updated",
                        "selected_domain_tag_ids": updated_tags,
                    }

            except Exception:
                # Keep backward compatibility with existing plain control messages.
                pass

            await websocket.send(json.dumps(response))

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
    if not pending_words:
        return None, "empty"
    
    # Do not send tiny stale fragments like "osuessa", "noin yhdellä", "myös sitten".
    # They cause unnatural append-only English and repetition.
    if len(pending_words) < QWEN_MIN_CONTEXT_WORDS:
        has_sentence_end = any(
            word.endswith((".", "!", "?"))
            for word in pending_words
        )

        if not has_sentence_end:
            return None, "hold_short_pending"

        if len(pending_words) < 4:
            return None, "hold_tiny_sentence_fragment"

    max_end = min(len(pending_words), QWEN_MAX_CONTEXT_WORDS)

    # Catch-up mode: if we are behind, send a bigger block.
    if pending_age >= QWEN_CATCHUP_AGE_SEC or len(pending_words) >= QWEN_CATCHUP_WORDS:
        best_sentence_end = None

        for i, word in enumerate(pending_words[:max_end]):
            end_index = i + 1

            if word.endswith((".", "!", "?")):
                best_sentence_end = end_index

        if best_sentence_end and best_sentence_end >= QWEN_MIN_CONTEXT_WORDS:
            return best_sentence_end, "catchup_sentence_block"

        catchup_end = min(len(pending_words), 32)
        return catchup_end, "catchup_context_block"

    # Normal mode: sentence boundary is useful only if it has enough context.
    for i, word in enumerate(pending_words[:max_end]):
        end_index = i + 1

        if (
            word.endswith((".", "!", "?"))
            and end_index >= QWEN_MIN_CONTEXT_WORDS
        ):
            return end_index, "qwen_sentence_block"

    # Normal mode: no comma segmentation. Wait for enough context.
    if (
        len(pending_words) >= QWEN_MIN_CONTEXT_WORDS
        and pending_age >= QWEN_MAX_WAIT_SEC
    ):
        return max_end, "qwen_context_block"

    return None, "hold_waiting_for_context"

def remove_adjacent_duplicate_words(text: str) -> str:
    words = text.split()
    cleaned = []

    for word in words:
        current_norm = normalize_word(word)

        if cleaned and normalize_word(cleaned[-1]) == current_norm:
            continue

        cleaned.append(word)

    return " ".join(cleaned)

def translate_exact_segment_with_qwen(
    segment_fi: str,
    history_pairs,
    current_subtitle_line: str = "",
    term_memory=None,
    lookahead_fi: str = "(none)",
    session_summary: str = "",
    session_glossary: list[dict] | None = None,
    active_domain_glossary_text: str = "(none active)",
    selected_domain_tag_text: str = "(none selected)",
) -> dict:
    """
    Realtime append translator.

    It receives a small Finnish chunk and returns ONLY the English words
    that should be appended to the current subtitle line.
    """

    context_lines = []

    for fi, en in history_pairs[-MAX_CONTEXT_PAIRS:]:
        context_lines.append(f"FI: {fi}")
        context_lines.append(f"EN: {en}")

    context_text = "\n".join(context_lines).strip() or "(none)"
    current_line = (current_subtitle_line or "").strip() or "(empty)"
    lookahead_fi = (lookahead_fi or "").strip() or "(none)"

    english_tail = format_recent_english_tail(
        history_pairs,
        current_subtitle_line,
    )

    finnish_tail = format_recent_finnish_tail(history_pairs)

    session_summary_text = (session_summary or "").strip() or "(none yet)"
    session_glossary_text = format_session_glossary(session_glossary or [])

    active_domain_glossary_text = (
        active_domain_glossary_text or ""
    ).strip() or "(none active)"

    selected_domain_tag_text = (
        selected_domain_tag_text or ""
    ).strip() or "(none selected)"

    system_prompt = (
        "You are a live interpreter translating Finnish speech into natural English subtitles. "
        "Translate meaning, not word-for-word. "
        "The English output is append-only: never change, restart, or repeat previous English words. "
        "Return valid JSON only."
    )

    user_prompt = f"""

    User-selected domain tags, use as high-level context:
    {selected_domain_tag_text}

    Prepared domain glossaries, use when relevant:
    {active_domain_glossary_text}

    Auto session summary, for disambiguation only:
    {session_summary_text}

    Auto session glossary, use only when relevant:
    {session_glossary_text}

    Previous Finnish context:
    {finnish_tail}

    Previous English context:
    {english_tail}

    Current unfinished English line:
    {current_line}

    Finnish ASR chunk to translate:
    {segment_fi}

    Finnish ASR lookahead, context only:
    {lookahead_fi}

    Return valid JSON only:
    {{
    "translation": "new English words to append only",
    "mode": "complete_chunk | open_partial"
    }}

    Rules:
    - Translate only the Finnish ASR chunk.
    - Do not translate words that appear only in the lookahead.
    - Use lookahead only to choose natural English grammar and continuation.
    - Output must append naturally after the Current unfinished English line.
    - Use the user-selected domain tags as high-level context for disambiguation.
    - Domain tags are not exact glossary entries; do not hallucinate technical terms that are not supported by the Finnish chunk or context.
    - Use the prepared domain glossaries to choose technical terminology.
    - Prepared domain glossaries are more reliable than noisy ASR spelling.
    - If a Finnish ASR word looks corrupted but clearly matches a prepared glossary term by context, use the prepared glossary meaning.
    - Use the auto session glossary to choose terminology.
    - If prepared domain glossary and auto session glossary conflict, prefer the prepared domain glossary unless the current speech clearly defines a different meaning.
    - If the Finnish ASR contains a corrupted variant of a glossary term, translate using the glossary meaning.
    - Do not create new glossary entries in this translation call.
    - Do not translate the glossary itself.
    - If the Current unfinished English line ends with an incomplete comparison, verb, preposition, or conjunction, continue the grammar directly.
    - Add a small missing connector when English requires it, such as "from", "to", "with", or "between".
    - Do not start a new clause if the previous English line is grammatically unfinished.
    - Do not repeat Previous English or Current unfinished English line.
    - Do not preserve Finnish word order, grammar, or punctuation when it sounds unnatural in English.
    - Fix obvious Finnish ASR errors when the intended meaning is clear from context.
    - The Finnish may contain ASR errors, repetitions, false starts, filler, or broken word order.
    - Do not translate corrupted ASR literally.
    - Translate technical terms by domain meaning, not literal dictionary meaning.
    - Omit filler when natural English would omit it.
    - If the ASR contains repeated alternatives, translate the intended meaning once.
    - If the chunk is too incomplete, filler-only, or unsafe to translate naturally, return an empty translation.
    - Use "complete_chunk" only when the Finnish chunk clearly completes a sentence or thought.
    - Otherwise use "open_partial".
    - Never start the translation with "...".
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
            "temperature": 0.1,
            "num_predict": 180,
            "num_ctx": 3072,
        },
    }

    data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            result = json.loads(resp.read().decode("utf-8"))

        content = result.get("message", {}).get("content", "").strip()
        parsed = extract_json_object(content)

        if not parsed:
            print("[qwen parse error]", content)
            return {"consume_fi": "", "translation": "", "mode": "reject"}

        consume_fi = segment_fi
        translation = sanitize_qwen_translation(
            str(parsed.get("translation", "")).strip()
        )
        mode = str(parsed.get("mode", "reject")).strip()

        clean_terms = []

        allowed_modes = {"complete_chunk", "open_partial"}

        if mode not in allowed_modes:
            mode = "open_partial"

        if not consume_fi or not translation:
            return {"consume_fi": "", "translation": "", "mode": "reject"}

        segment_norm = normalize_text_for_filter(segment_fi)
        consume_norm = normalize_text_for_filter(consume_fi)

        if not segment_norm.startswith(consume_norm):
            print("[qwen consume_fi not prefix]", consume_fi)
            return {"consume_fi": "", "translation": "", "mode": "reject"}

        return {
            "consume_fi": consume_fi,
            "translation": translation,
            "mode": mode,
            "terms": clean_terms,

        }

    except Exception as e:
        print("[qwen error]", e)
        return {"consume_fi": "", "translation": "", "mode": "reject"}

def build_session_glossary_with_qwen(
    glossary_history: list[tuple[str, str]],
    existing_glossary: list[dict],
) -> dict:
    recent_context = "\n".join(
        f"FI: {fi}\nEN: {en}"
        for fi, en in glossary_history[-GLOSSARY_MAX_HISTORY_PAIRS:]
    ).strip()

    existing = format_session_glossary(existing_glossary)

    system_prompt = (
        "You build temporary terminology memory for a live Finnish-to-English interpreting session. "
        "Return valid JSON only."
    )

    user_prompt = f"""
Existing session glossary:
{existing}

Recent accepted transcript:
{recent_context}

Return valid JSON only:
{{
  "session_summary": "1-2 sentence summary of the current lecture topic",
  "terms": [
    {{
      "canonical_fi": "correct Finnish base term",
      "en": "best English translation",
      "variants_seen": ["ASR variants or inflected forms seen"],
      "confidence": 0.0,
      "evidence": "short reason from the transcript"
    }}
  ]
}}

Rules:
- The Finnish transcript may contain ASR errors.
- Infer the intended technical term from context.
- Normalize ASR mistakes to the correct Finnish base term.
- If a weird ASR word is probably a variant of an existing term, add it to variants_seen; do not create a new term.
- Only include technical/domain terms useful for future translation.
- Do not include filler words, general verbs, normal grammar words, or whole sentences.
- Do not blindly copy a wrong English translation from the transcript; infer the best terminology from context.
- If unsure, omit the term.
- Use confidence >= 0.80 only.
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
            "temperature": 0.1,
            "num_predict": 500,
            "num_ctx": 4096,
        },
    }

    data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            result = json.loads(resp.read().decode("utf-8"))

        content = result.get("message", {}).get("content", "").strip()
        parsed = extract_json_object(content)

        if not parsed:
            print("[glossary parse error]", content)
            return {"session_summary": "", "terms": []}

        return {
            "session_summary": str(parsed.get("session_summary", "")).strip(),
            "terms": parsed.get("terms", []),
        }

    except Exception as e:
        print("[glossary qwen error]", e)
        return {"session_summary": "", "terms": []}

def is_glossary_busy() -> bool:
    with glossary_busy_lock:
        return glossary_busy


def set_glossary_busy(value: bool):
    global glossary_busy

    with glossary_busy_lock:
        glossary_busy = value


def submit_glossary_request(request: dict) -> bool:
    global glossary_busy

    with glossary_busy_lock:
        if glossary_busy:
            return False

        glossary_busy = True

    try:
        glossary_request_queue.put_nowait(request)
        return True
    except queue.Full:
        with glossary_busy_lock:
            glossary_busy = False
        return False


def glossary_worker_loop():
    while True:
        request = glossary_request_queue.get()

        start = time.perf_counter()

        result = build_session_glossary_with_qwen(
            request["glossary_history"],
            request["session_glossary"],
        )

        wall_time = time.perf_counter() - start

        glossary_result_queue.put({
            "id": request["id"],
            "wall_time": wall_time,
            "result": result,
        })

        set_glossary_busy(False)


def start_glossary_worker_thread():
    thread = threading.Thread(
        target=glossary_worker_loop,
        daemon=True,
    )
    thread.start()

def is_compatible_start(previous: str, current: str) -> bool:
    if not previous:
        return False

    if current.startswith(previous):
        return True

    if previous.startswith(current):
        return True

    return False

def should_hold_turn_start(raw_text: str, recent_rms: float, state: dict) -> bool:
    clean = normalize_text_for_filter(raw_text)

    if not clean:
        return True

    if recent_rms < MIN_RECENT_AUDIO_RMS:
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
    """
    Submit one async translation request.

    Important:
    - Only one request may be in flight.
    - No backlog is allowed.
    - ASR continues while Qwen works.
    """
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

        qwen_start = time.perf_counter()

        segment_fi = request["segment_fi"]

        qwen_result = translate_exact_segment_with_qwen(
            segment_fi,
            request["history_pairs"],
            request["current_subtitle_line"],
            request.get("term_memory", []),
            request.get("lookahead_fi", "(none)"),
            request.get("session_summary", ""),
            request.get("session_glossary", []),
            request.get("active_domain_glossary_text", "(none active)"),
            request.get("selected_domain_tag_text", "(none selected)"),
        )

        qwen_wall_time = time.perf_counter() - qwen_start

        translation_result_queue.put({
            "id": request["id"],
            "segment_fi": segment_fi,
            "segment_reason": request["segment_reason"],
            "segment_wait_audio": request["segment_wait_audio"],
            "created_audio_time": request["created_audio_time"],
            "pending_start_index": request["pending_start_index"],
            "qwen_wall_time": qwen_wall_time,
            "qwen_result": qwen_result,
        })


def start_realtime_translation_worker_thread():
    thread = threading.Thread(
        target=realtime_translation_worker_loop,
        daemon=True,
    )
    thread.start()


def should_finalize_subtitle_line(line: str) -> bool:
    line = line.strip()

    if not line:
        return False

    if line.endswith((".", "!", "?")):
        return True

    if len(line) >= SUBTITLE_MAX_CHARS:
        return True

    return False

def live_processing_loop(model):
    global total_samples_seen

    all_domain_glossaries = load_domain_glossaries(GLOSSARY_DIR)
    active_domain_glossaries = []
    active_domain_glossary_text = "(none active)"

    committed_words = []
    last_committed_end_time = 0.0

    last_words = []
    last_window_start_time = 0.0
    silence_started_at = None

    pending_start_word_index = 0
    pending_open_time = None

    translation_history = []
    glossary_history = []

    current_subtitle_line = ""
    term_memory = []

    session_summary = ""
    session_glossary = []
    accepted_since_glossary_build = 0
    glossary_request_id = 0

    last_processed_sample_count = -1
    last_rejected_segment_fi = None
    last_audio_time_seen = 0.0

    turn_start_gate_active = True
    turn_start_state = {
        "last_norm": "",
        "confirm_count": 0,
    }

    def try_submit_next_segment(
        current_audio_time: float,
        trigger: str,
        force_final: bool = False,
    ) -> bool:
        """
        Try to submit the next untranslated Finnish segment to Qwen.

        Important:
        - Keeps the current one-Qwen anti-repetition design.
        - Does not queue unstable segments while Qwen is busy.
        - Can be called after ASR commits, after Qwen finishes, or during silence.
        """
        nonlocal pending_open_time

        if is_translation_busy():
            print(f"[NO_SUBMIT] qwen_busy trigger={trigger}")
            return False

        pending_words = committed_words[pending_start_word_index:]

        if not pending_words:
            pending_open_time = None
            return False

        effective_audio_time = current_audio_time

        if effective_audio_time <= 0:
            effective_audio_time = last_audio_time_seen

        if pending_open_time is None:
            pending_open_time = effective_audio_time

        pending_age = max(0.0, effective_audio_time - pending_open_time)

        # First subtitle only: send earlier so startup does not wait 10–12 seconds.
        # After the first accepted translation, normal Qwen chunking takes over again.
        if (
            not force_final
            and not translation_history
            and len(pending_words) >= STARTUP_QWEN_MIN_CONTEXT_WORDS
            and pending_age >= STARTUP_QWEN_MAX_WAIT_SEC
        ):
            segment_end = min(len(pending_words), QWEN_MAX_CONTEXT_WORDS)
            segment_reason = "startup_fast_block"

        elif force_final:
            segment_end = min(len(pending_words), QWEN_MAX_CONTEXT_WORDS)
            segment_reason = "final_flush"

        else:
            segment_end, segment_reason = choose_segment_end(
                pending_words,
                pending_age,
                last_rejected_segment_fi,
            )

        print(
            f"[SEGMENT_DECISION] trigger={trigger} "
            f"reason={segment_reason} "
            f"pending_age={pending_age:.2f}s "
            f"pending_words={len(pending_words)}"
        )

        if segment_end is None:
            print("[NO_SEGMENT]", segment_reason)
            return False

        segment_words = pending_words[:segment_end]
        segment_fi = detokenize(segment_words)

        # Lookahead is context only. Qwen must not translate it, and the app
        # must not consume/display it from this request.
        committed_lookahead_words = pending_words[
            segment_end:segment_end + QWEN_LOOKAHEAD_WORDS
        ]

        remaining_lookahead_slots = max(
            0,
            QWEN_LOOKAHEAD_WORDS - len(committed_lookahead_words),
        )

        provisional_lookahead_words = build_provisional_lookahead_words(
            last_words=last_words,
            last_window_start_time=last_window_start_time,
            last_committed_end_time=last_committed_end_time,
            max_words=remaining_lookahead_slots,
        )

        lookahead_words = committed_lookahead_words + provisional_lookahead_words
        lookahead_fi = detokenize(lookahead_words) if lookahead_words else "(none)"

        print("[SEGMENT_FI]", segment_fi)
        print("[LOOKAHEAD_FI]", lookahead_fi)

        if (
            segment_fi == last_rejected_segment_fi
            and segment_reason != "sentence_punctuation"
        ):
            print("[SEGMENT_SKIP_PREVIOUSLY_REJECTED]", segment_fi)
            return False

        segment_wait_audio = max(0.0, effective_audio_time - pending_open_time)

        print(f"[SEGMENT_WAIT_AUDIO] {segment_wait_audio:.2f}s")

                # Select active prepared glossaries from recent committed Finnish speech.
        recent_fi_for_glossary = detokenize(committed_words)[-DOMAIN_GLOSSARY_RECENT_FI_CHARS:]

        active_domain_glossaries_now = select_active_domain_glossaries(
            all_domain_glossaries,
            recent_fi_for_glossary,
        )

        active_domain_glossary_text_now = format_active_domain_glossaries(
            active_domain_glossaries_now,
        )

        if active_domain_glossaries_now:
            print("[ACTIVE_DOMAIN_GLOSSARIES]")
            for glossary in active_domain_glossaries_now:
                print(
                    f"- {glossary.get('id')} "
                    f"score={glossary.get('_score')} "
                    f"hits={glossary.get('_hits')}"
                )

        selected_domain_tag_ids_now = get_selected_domain_tag_ids()
        selected_domain_tag_text_now = format_selected_domain_tags(
            selected_domain_tag_ids_now,
        )

        if ENABLE_DOMAIN_TAG_PROMPT:
            print("[SELECTED_DOMAIN_TAGS]", selected_domain_tag_ids_now)

        request_id = next_translation_request_id()

        request = {
            "id": request_id,
            "segment_fi": segment_fi,
            "lookahead_fi": lookahead_fi,
            "segment_reason": segment_reason,
            "segment_wait_audio": segment_wait_audio,
            "created_audio_time": effective_audio_time,
            "pending_start_index": pending_start_word_index,
            "history_pairs": list(translation_history),
            "term_memory": list(term_memory),
            "current_subtitle_line": current_subtitle_line,
            "session_summary": session_summary,
            "session_glossary": list(session_glossary),
            "active_domain_glossary_text": active_domain_glossary_text_now,
            "active_domain_glossary_ids": [
                g.get("id", "")
                for g in active_domain_glossaries_now
            ],
            "selected_domain_tag_text": selected_domain_tag_text_now,
            "selected_domain_tag_ids": selected_domain_tag_ids_now,
        }

        submitted = submit_translation_request(request)

        if submitted:
            print(
                f"[ASYNC_QWEN_SUBMIT] id={request_id} "
                f"trigger={trigger} "
                f"reason={segment_reason} "
                f"segment={segment_fi}"
            )
            append_test_log(
                "QWEN_SUBMIT",
                request_id=request_id,
                trigger=trigger,
                segment_reason=segment_reason,
                segment_wait_audio=f"{segment_wait_audio:.2f}",
                segment_fi=segment_fi,
                lookahead_fi=lookahead_fi,
                current_audio_time=f"{effective_audio_time:.2f}",
                active_domain_glossary_ids=request["active_domain_glossary_ids"],
                selected_domain_tag_ids=request["selected_domain_tag_ids"],
            )
            return True

        print("[ASYNC_QWEN_BUSY_SKIP]", segment_fi)
        return False

    def try_submit_glossary_build(trigger: str) -> bool:
        """
        Build/update the automatic session glossary only when it is safe.

        Important:
        - Uses accepted FI/EN transcript history, not raw untrusted ASR alone.
        - Does not run while Qwen is translating subtitles.
        - Does not run when untranslated committed words are waiting.
        """
        nonlocal accepted_since_glossary_build
        nonlocal glossary_request_id

        if not ENABLE_AUTO_GLOSSARY:
            return False

        if is_translation_busy():
            return False

        if is_glossary_busy():
            return False

        # Do not steal Qwen if there is untranslated speech waiting.
        if pending_start_word_index < len(committed_words):
            return False

        if len(glossary_history) < GLOSSARY_MIN_HISTORY_PAIRS:
            return False

        if accepted_since_glossary_build < GLOSSARY_BUILD_EVERY_ACCEPTED:
            return False

        glossary_request_id += 1

        request = {
            "id": glossary_request_id,
            "glossary_history": list(glossary_history[-GLOSSARY_MAX_HISTORY_PAIRS:]),
            "session_glossary": list(session_glossary),
        }

        submitted = submit_glossary_request(request)

        if submitted:
            accepted_since_glossary_build = 0

            append_test_log(
                "GLOSSARY_SUBMIT",
                request_id=glossary_request_id,
                trigger=trigger,
                history_pairs=len(glossary_history),
                existing_terms=len(session_glossary),
            )

            print(
                f"[GLOSSARY_SUBMIT] id={glossary_request_id} "
                f"history_pairs={len(glossary_history)} "
                f"existing_terms={len(session_glossary)}"
            )

            return True

        return False

    def apply_translation_result(result: dict):
        nonlocal pending_start_word_index
        nonlocal pending_open_time
        nonlocal translation_history
        nonlocal glossary_history
        nonlocal current_subtitle_line
        nonlocal last_rejected_segment_fi
        nonlocal term_memory
        nonlocal session_summary
        nonlocal session_glossary
        nonlocal accepted_since_glossary_build

        set_translation_busy(False)

        qwen_result = result.get("qwen_result", {})
        consume_fi = qwen_result.get("consume_fi", "")
        translation_en = qwen_result.get("translation", "")
        translation_mode = qwen_result.get("mode", "reject")

        current_pending_words = committed_words[pending_start_word_index:]
        consume_end = count_prefix_words_for_consumed_fi(
            current_pending_words,
            consume_fi,
        )

        segment_reason = result.get("segment_reason", "")

        if consume_end is not None:
            consumed_candidate_words = current_pending_words[:consume_end]
            consume_safe = is_safe_consume_end(
                consumed_candidate_words,
                consume_end,
                segment_reason,
            )
        else:
            consumed_candidate_words = []
            consume_safe = False

        qwen_wall_time = result.get("qwen_wall_time", 0.0)
        segment_wait_audio = result.get("segment_wait_audio", 0.0)

        print(f"[ASYNC_QWEN_RESULT] id={result.get('id')}")
        print(f"[QWEN_WALL_TIME] {qwen_wall_time:.2f}s")
        print(
            f"[APPROX_TOTAL_DELAY] "
            f"{segment_wait_audio + SAFETY_DELAY + qwen_wall_time:.2f}s"
        )
        print("[QWEN_TRANSLATION]", translation_en)
        print("[QWEN_MODE]", translation_mode)
        print("[QWEN_CONSUME_FI]", consume_fi)
        print("[QWEN_CONSUME_WORDS]", consume_end)
        print("[QWEN_CONSUME_SAFE]", consume_safe)

        if (
            translation_en
            and translation_mode in {"complete_chunk", "open_partial"}
            and consume_end is not None
            and consume_safe
        ):
            last_rejected_segment_fi = None

            consumed_fi = detokenize(consumed_candidate_words)

            print("[SEGMENT_CONSUMED_FI]", consumed_fi)

            current_subtitle_line = join_text(
                current_subtitle_line,
                translation_en,
            )

            print("[SUBTITLE_APPEND]", translation_en)
            print("[SUBTITLE_LINE]", current_subtitle_line)

            append_test_log(
                "TRANSLATION_ACCEPTED",
                request_id=result.get("id"),
                segment_reason=segment_reason,
                mode=translation_mode,
                fi=consumed_fi,
                en=translation_en,
                subtitle_line=current_subtitle_line,
                qwen_wall_time=f"{qwen_wall_time:.2f}",
                segment_wait_audio=f"{segment_wait_audio:.2f}",
                approx_total_delay=f"{segment_wait_audio + SAFETY_DELAY + qwen_wall_time:.2f}",
            )

            send_translation_to_ui(translation_en)
            send_bilinguala_to_ui(consumed_fi, translation_en)
            send_subtitles_to_ui(current_subtitle_line)

            translation_history.append((consumed_fi, translation_en))
            translation_history = translation_history[-MAX_CONTEXT_PAIRS:]

            # Longer accepted transcript history for automatic session glossary.
            # This is separate from translation_history because translation_history
            # stays short for realtime prompt latency.
            glossary_history.append((consumed_fi, translation_en))
            glossary_history = glossary_history[-GLOSSARY_MAX_HISTORY_PAIRS:]
            accepted_since_glossary_build += 1

            new_terms = qwen_result.get("terms", [])

            if new_terms:
                term_memory = update_term_memory(term_memory, new_terms)
                print("[TERM_MEMORY]", term_memory)

            pending_start_word_index += consume_end

            pending_words_after = committed_words[pending_start_word_index:]
            pending_fi_after = detokenize(pending_words_after)

            print("[PENDING_FI_AFTER_SEGMENT]", pending_fi_after)

            if (
                translation_mode == "complete_chunk"
                and should_finalize_subtitle_line(current_subtitle_line)
            ):
                print("[SUBTITLE_FINAL]", current_subtitle_line)
                current_subtitle_line = ""

            if pending_fi_after:
                pending_open_time = last_audio_time_seen
                # Key fix:
                # Qwen finishing should immediately feed the next ready segment.
                try_submit_next_segment(
                    last_audio_time_seen,
                    trigger="after_qwen_result",
                )
            else:
                pending_open_time = None
                try_submit_glossary_build("after_translation_accept")

            return

        if consume_end is None and consume_fi:
            print("[ASYNC_QWEN_STALE_RESULT_DISCARDED]", consume_fi)
            append_test_log(
                "TRANSLATION_STALE_DISCARDED",
                request_id=result.get("id"),
                segment_reason=segment_reason,
                consume_fi=consume_fi,
                translation_en=translation_en,
            )

            # The ASR changed while Qwen was translating.
            # That is okay. Try again from the newest pending text.
            try_submit_next_segment(
                last_audio_time_seen,
                trigger="after_stale_qwen_result",
            )
            return

        print("[SEGMENT_REJECTED_BY_QWEN] empty translation")
        append_test_log(
            "TRANSLATION_REJECTED",
            request_id=result.get("id"),
            segment_reason=segment_reason,
            segment_fi=result.get("segment_fi"),
            consume_fi=consume_fi,
            translation_en=translation_en,
            mode=translation_mode,
            consume_end=consume_end,
            consume_safe=consume_safe,
        )
        last_rejected_segment_fi = result.get("segment_fi")

        # Conservative hard-boundary drop only if the old segment still matches
        # the current pending prefix.
        if segment_reason == "sentence_punctuation":
            original_segment_fi = result.get("segment_fi", "")
            original_end = count_prefix_words_for_consumed_fi(
                current_pending_words,
                original_segment_fi,
            )

            if original_end is not None:
                print("[SEGMENT_DROPPED_EMPTY_HARD_BOUNDARY]", original_segment_fi)

                pending_start_word_index += original_end

                pending_words_after = committed_words[pending_start_word_index:]
                pending_fi_after = detokenize(pending_words_after)

                print("[PENDING_FI_AFTER_DROP]", pending_fi_after)

                if pending_fi_after:
                    pending_open_time = last_audio_time_seen
                else:
                    pending_open_time = None
        # Qwen rejected this chunk.
        # Since last_rejected_segment_fi is now set, choose_segment_end()
        # can avoid submitting the exact same segment again.
        try_submit_next_segment(
            last_audio_time_seen,
            trigger="after_qwen_reject",
        )

    print("\n[start LIVE browser microphone streaming test]")
    print("Open the browser UI and speak Finnish. Press Ctrl+C to stop.\n")

    
    while True:
        time.sleep(STEP_SEC)

        # Always handle completed Qwen results, even if no new audio arrived.
        while True:
            try:
                result = translation_result_queue.get_nowait()
            except queue.Empty:
                break

            apply_translation_result(result)

        # Handle completed automatic glossary builds.
        while True:
            try:
                glossary_result = glossary_result_queue.get_nowait()
            except queue.Empty:
                break

            result_data = glossary_result.get("result", {})
            proposed_summary = str(result_data.get("session_summary", "")).strip()
            proposed_terms = result_data.get("terms", [])

            if proposed_summary:
                session_summary = proposed_summary

            old_count = len(session_glossary)
            session_glossary = merge_session_glossary(
                session_glossary,
                proposed_terms,
            )

            append_test_log(
                "GLOSSARY_ACCEPTED",
                request_id=glossary_result.get("id"),
                qwen_wall_time=f"{glossary_result.get('wall_time', 0.0):.2f}",
                session_summary=session_summary,
                old_terms=old_count,
                new_terms=len(session_glossary),
                glossary=format_session_glossary(session_glossary),
            )

            print("[SESSION_SUMMARY]", session_summary)
            print("[SESSION_GLOSSARY]")
            print(format_session_glossary(session_glossary))
        
        # If Qwen is free and untranslated committed words already exist,
        # keep draining them even if the speaker is silent or ASR has no new commit.
        if (
            pending_start_word_index < len(committed_words)
            and not is_translation_busy()
        ):
            try_submit_next_segment(
                last_audio_time_seen,
                trigger="idle_drain",
            )

        with audio_lock:
            if not audio_chunks:
                continue

            sample_count = total_samples_seen
            audio_buffer = np.concatenate(list(audio_chunks))
            current_audio_time = sample_count / 16000.0
            last_audio_time_seen = current_audio_time

        # If no new browser audio samples arrived, do not re-transcribe
        # the same old buffer forever.
        if sample_count == last_processed_sample_count:
            continue

        last_processed_sample_count = sample_count

        if len(audio_buffer) < int(1.0 * 16000):
            continue

        window_samples = int(WINDOW_SEC * 16000)
        audio_window = audio_buffer[-window_samples:]

        window_rms = audio_rms(audio_window)

        recent_samples = int(RECENT_AUDIO_SEC * 16000)
        recent_audio = audio_buffer[-recent_samples:]
        recent_rms = audio_rms(recent_audio)

        print(
            f"[AUDIO_RMS] recent={recent_rms:.5f} window={window_rms:.5f}",
            flush=True,
        )

        if recent_rms < MIN_RECENT_AUDIO_RMS:
            if silence_started_at is None:
                silence_started_at = current_audio_time

            silence_duration = current_audio_time - silence_started_at

            print(
                f"[AUDIO_GATE] silence rms={recent_rms:.5f} "
                f"duration={silence_duration:.2f}s"
            )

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
                    print("[ASR_FINAL_FLUSH]", detokenize(new_words))
                    print("[FULL_COMMITTED]", detokenize(committed_words))

                    pending_words = committed_words[pending_start_word_index:]
                    pending_fi = detokenize(pending_words)

                    if pending_fi and pending_open_time is None:
                        pending_open_time = current_audio_time

                    print("[PENDING_FI]", pending_fi)
                    append_test_log(
                        "ASR_FINAL_FLUSH",
                        new_fi=detokenize(new_words),
                        full_committed=detokenize(committed_words),
                        pending_fi=pending_fi,
                        current_audio_time=f"{current_audio_time:.2f}",
                    )

                try_submit_next_segment(
                    current_audio_time,
                    trigger="final_silence_flush",
                    force_final=True,
                )

            continue
        else:
            silence_started_at = None

        window_start_time = max(
            0.0,
            current_audio_time - (len(audio_window) / 16000.0),
        )

        commit_before_time = current_audio_time - SAFETY_DELAY

        raw_text, words = transcribe_window(model, audio_window)

        last_words = words
        last_window_start_time = window_start_time

        print("\n---")
        print(f"[time] {current_audio_time:.1f}s")
        print("[raw window]", raw_text)

        if (
            not committed_words
            and current_audio_time <= STARTUP_GREETING_GUARD_SEC
            and is_common_silence_hallucination(raw_text)
        ):
            print("[SKIP] startup greeting hallucination:", raw_text)
            continue


        # Stronger end-of-audio guard:
        # skip known outro phrases even if there is pending text.
        if recent_rms < MIN_RECENT_AUDIO_RMS and is_end_hallucination(raw_text):
            print("[SKIP] end hallucination:", raw_text)
            continue

        if not raw_text:
            print("[COMMIT]")
            continue

        if is_repetition_hallucination(raw_text):
            print("[SKIP] repetition hallucination")
            continue

        if turn_start_gate_active:
            hold_start = should_hold_turn_start(
                raw_text,
                recent_rms,
                turn_start_state,
            )

            if hold_start:
                print("[TURN_START_GATE] holding unstable start:", raw_text)
                continue

            print("[TURN_START_GATE] start confirmed:", raw_text)
            turn_start_gate_active = False

        new_words, last_committed_end_time = commit_ready_asr_words(
            words=words,
            window_start_time=window_start_time,
            current_audio_time=current_audio_time,
            last_committed_end_time=last_committed_end_time,
            committed_words=committed_words,
            force_final=False,
        )

        print(
            f"[ASR_COMMIT_READY] committed={len(new_words)} "
            f"last_end={last_committed_end_time:.2f}"
        )

        prefix_changed = False

        punct_changed = patch_pending_punctuation_from_raw(
            committed_words,
            pending_start_word_index,
            raw_text,
        )

        if new_words or prefix_changed or punct_changed:
            new_text = detokenize(new_words)
            full_committed = detokenize(committed_words)

            if new_text:
                print("[COMMIT]", new_text)
            else:
                print("[COMMIT]")

            print("[FULL COMMITTED]", full_committed)

            pending_words = committed_words[pending_start_word_index:]
            pending_fi = detokenize(pending_words)

            if pending_fi and pending_open_time is None:
                pending_open_time = current_audio_time

            print("[PENDING_FI]", pending_fi)
            append_test_log(
                "ASR_COMMIT",
                new_fi=new_text,
                full_committed=full_committed,
                pending_fi=pending_fi,
                current_audio_time=f"{current_audio_time:.2f}",
            )

            try_submit_next_segment(
                current_audio_time,
                trigger="asr_commit",
            )

        else:
            print("[COMMIT]")


async def main_async():
    init_test_run_folder()
    print("[DOMAIN_TAGS_DEFAULT]", get_selected_domain_tag_ids(), flush=True)
    print("[model] loading Faster-Whisper:", MODEL_NAME)

    model = WhisperModel(
        MODEL_NAME,
        device="cuda",
        compute_type="float16",
    )

    print("[qwen warmup]")
    _ = translate_exact_segment_with_qwen("Hei.", [])
    print("[qwen warmup done]")

    start_realtime_translation_worker_thread()
    print("[qwen async worker] started")

    start_glossary_worker_thread()
    print("[glossary worker] started")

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

# UI
# =========================
# Minimal browser subtitle UI websocket
# =========================

ENABLE_UI = True
TRANSLATION_MODE = "fi-en"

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
        await websocket.wait_closed()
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
