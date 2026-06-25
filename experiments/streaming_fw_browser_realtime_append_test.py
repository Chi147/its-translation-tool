import time
import re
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

MODEL_NAME = "large-v3"
LANGUAGE = "fi"

STEP_SEC = 0.25          # realtime mode: ask Whisper often
WINDOW_SEC = 5.0        # shorter window for lower latency
SAFETY_DELAY = 0.9     # realtime mode: lower stability delay

OLLAMA_URL = "http://localhost:11434/api/chat"
QWEN_MODEL = "qwen3.6:27b"
MAX_CONTEXT_PAIRS = 8

SUBTITLE_MAX_CHARS = 84

MIN_SEGMENT_WORDS = 4
LOOKAHEAD_WORDS = 1


PHRASE_MIN_WORDS = 4
PHRASE_MAX_WORDS = 6
PHRASE_MAX_AGE_SEC = 1.2

CATCHUP_PENDING_AGE_SEC = 8.0
CATCHUP_PENDING_WORDS = 14
CATCHUP_MAX_WORDS = 12

RECENT_AUDIO_SEC = 0.75
MIN_RECENT_AUDIO_RMS = 0.008
STARTUP_GREETING_GUARD_SEC = 10.0


def audio_rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0

    return float(np.sqrt(np.mean(np.square(audio))))


def normalize_text_for_filter(text: str) -> str:
    words = re.findall(r"\w+", text.lower())
    return " ".join(words).strip()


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

def add_word_smart(committed_words, new_words, word: str) -> bool:
    """
    Add word to new_words, but if it is a correction/extension
    of the previous word fragment, replace the old fragment instead.

    Returns True if this is a new emitted word.
    Returns False if it only corrected/replaced an old word.
    """
    clean_current = normalize_word(word)

    if not clean_current:
        return False

    # Prefer comparing with new_words first, because current batch may contain:
    # ["tarinank", "tarinankerront", "tarinankerrontaa"]
    if new_words:
        previous = new_words[-1]
        clean_previous = normalize_word(previous)

        # virall -> virallista
        # tarinank -> tarinankerront
        if (
            len(clean_previous) >= 4
            and clean_current.startswith(clean_previous)
            and len(clean_current) > len(clean_previous)
        ):
            new_words[-1] = word
            return False

        # If current is shorter fragment of previous, skip it.
        if (
            len(clean_current) >= 4
            and clean_previous.startswith(clean_current)
            and len(clean_previous) > len(clean_current)
        ):
            return False

        # Exact adjacent duplicate.
        if clean_current == clean_previous:
            return False

        new_words.append(word)
        return True

    # If new_words is empty, compare with already committed last word.
    if committed_words:
        previous = committed_words[-1]
        clean_previous = normalize_word(previous)

        # Replace committed fragment with fuller corrected word.
        # Example: committed last word "virall", new word "virallista"
        if (
            len(clean_previous) >= 4
            and clean_current.startswith(clean_previous)
            and len(clean_current) > len(clean_previous)
        ):
            committed_words[-1] = word
            return False

        # Skip shorter fragment.
        if (
            len(clean_current) >= 4
            and clean_previous.startswith(clean_current)
            and len(clean_previous) > len(clean_current)
        ):
            return False

        # Exact adjacent duplicate.
        if clean_current == clean_previous:
            return False

    new_words.append(word)
    return True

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

def repair_pending_prefix_from_raw(
    committed_words,
    pending_start_word_index: int,
    raw_text: str,
    repair_state: dict,
) -> bool:
    """
    Conservative repair for early ASR mistakes inside untranslated pending text.

    This is intentionally cautious:
    - It only repairs the untranslated pending source.
    - It only repairs a short prefix before a stable anchor.
    - The replacement prefix must contain a long word, usually a real term/name.
      This blocks bad repairs like "Kun pankki" -> "Kaikki".
    - The same repair candidate must appear in two consecutive raw windows.

    Example good repair:
        pending: siljenssi on tämän hetken suosikkisanoja
        raw:     Resilienssi on tämän hetken suosikkisanoja

    Example blocked repair:
        pending: Kun pankki toimii...
        raw:     Kaikki toimii...
    """

    def clear_candidate():
        repair_state["key"] = None
        repair_state["words"] = None

    if not raw_text:
        clear_candidate()
        return False

    if pending_start_word_index >= len(committed_words):
        clear_candidate()
        return False

    raw_words = raw_text.split()
    pending_words = committed_words[pending_start_word_index:]

    if len(raw_words) < 4 or len(pending_words) < 4:
        clear_candidate()
        return False

    raw_clean = [normalize_word(w) for w in raw_words]
    pending_clean = [normalize_word(w) for w in pending_words]

    MIN_ANCHOR = 3
    MAX_PREFIX_SHIFT = 2

    max_p_i = min(MAX_PREFIX_SHIFT, len(pending_clean) - MIN_ANCHOR)
    max_r_i = min(MAX_PREFIX_SHIFT, len(raw_clean) - MIN_ANCHOR)

    best_candidate = None

    for p_i in range(max_p_i + 1):
        for r_i in range(max_r_i + 1):
            anchor_len = 0

            while (
                p_i + anchor_len < len(pending_clean)
                and r_i + anchor_len < len(raw_clean)
                and pending_clean[p_i + anchor_len] == raw_clean[r_i + anchor_len]
            ):
                anchor_len += 1

            if anchor_len < MIN_ANCHOR:
                continue

            old_prefix_words = pending_words[:p_i]
            new_prefix_words = raw_words[:r_i]

            old_prefix = [normalize_word(w) for w in old_prefix_words]
            new_prefix = [normalize_word(w) for w in new_prefix_words]

            if old_prefix == new_prefix:
                continue

            # Do not allow deletion-only repairs.
            if not new_prefix_words:
                continue

            # Conservative guard:
            # Only allow prefix repair if the new prefix contains a long term/name.
            # This allows "Resilienssi", "Digitaalinen", etc.,
            # but blocks common phrase rewrites like "Kun pankki" -> "Kaikki".
            has_long_replacement_word = any(
                len(normalize_word(w)) >= 8 for w in new_prefix_words
            )

            if not has_long_replacement_word:
                continue

            repaired_pending_words = raw_words[:r_i] + pending_words[p_i:]

            old_pending = detokenize(pending_words)
            new_pending = detokenize(repaired_pending_words)

            key = (
                normalize_text_for_filter(old_pending),
                normalize_text_for_filter(new_pending),
            )

            best_candidate = {
                "key": key,
                "words": repaired_pending_words,
                "old_pending": old_pending,
                "new_pending": new_pending,
            }

            break

        if best_candidate is not None:
            break

    if best_candidate is None:
        clear_candidate()
        return False

    # Require the same candidate twice in a row.
    if repair_state.get("key") != best_candidate["key"]:
        repair_state["key"] = best_candidate["key"]
        repair_state["words"] = best_candidate["words"]

        print(
            "[PREFIX_REPAIR_CANDIDATE] waiting confirmation:",
            best_candidate["old_pending"],
            "->",
            best_candidate["new_pending"],
        )

        return False

    committed_words[pending_start_word_index:] = best_candidate["words"]

    print(
        "[PREFIX_REPAIR_CONFIRMED]",
        best_candidate["old_pending"],
        "->",
        best_candidate["new_pending"],
    )

    clear_candidate()
    return True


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
    return text.strip()


def is_safe_consume_end(candidate_words, consume_end, segment_reason: str) -> bool:
    """
    Prevent consuming a likely unfinished ASR fragment.

    If Qwen consumes all candidate words and the final consumed word has no
    punctuation, that final word may be a fragment like:
        koh -> kohdalle
        huoltov -> huoltovarmuuskin
        olosuhte -> olosuhteissa

    So keep LOOKAHEAD_WORDS unconsumed unless the boundary has punctuation.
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
    }:
        return not looks_like_asr_fragment(last_word)

    # Safe if Qwen leaves at least LOOKAHEAD_WORDS after the consumed prefix.
    if consume_end <= len(candidate_words) - LOOKAHEAD_WORDS:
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

def is_probably_unsafe_end(word: str) -> bool:
    """
    Avoid cutting a segment after words that usually need something after them.
    This is not translation. This is just live chunk boundary control.
    """
    clean = normalize_word(word)

    unsafe_words = {
        "on",       # is / has
        "ja",       # and
        "mutta",    # but
        "koska",    # because
        "joten",    # so / therefore
        "että",     # that
        "kuin",     # than / as
        "hyvin",    # very
        "yksi",     # one
        "kaksi",
        "kolme",
        "neljä",
        "viisi",
        "kuusi",
        "seitsemän",
        "kahdeksan",
        "yhdeksän",
        "kymmenen",
    }

    if clean in unsafe_words:
        return True

    if clean.isdigit():
        return True

    return False


def choose_segment_end(
    pending_words,
    pending_age: float,
    blocked_segment_fi: str = None,
):
    """
    Hybrid live phrase chunker.

    Goal:
    - Prefer natural phrase chunks, around 4–6 words.
    - Flush at punctuation/comma when available.
    - Avoid tiny 2–3 word Qwen calls unless there is punctuation.
    - Catch up with larger chunks if pending is already old.
    """

    if not pending_words:
        return None, "empty"

    def is_blocked(end_index: int) -> bool:
        if not blocked_segment_fi:
            return False
        return detokenize(pending_words[:end_index]) == blocked_segment_fi

    # 0. Catch-up mode.
    # If pending is already old, 4–6 words may still be too slow.
    if pending_age >= CATCHUP_PENDING_AGE_SEC or len(pending_words) >= CATCHUP_PENDING_WORDS:
        limit = min(len(pending_words), CATCHUP_MAX_WORDS)

        # Prefer sentence boundary.
        for end_index in range(limit, PHRASE_MIN_WORDS - 1, -1):
            word = pending_words[end_index - 1]

            if word.endswith((".", "!", "?")) and not is_blocked(end_index):
                return end_index, "catchup_sentence"

        # Prefer comma boundary.
        for end_index in range(limit, PHRASE_MIN_WORDS - 1, -1):
            word = pending_words[end_index - 1]

            if word.endswith(",") and not is_blocked(end_index):
                return end_index, "catchup_comma"

        # Otherwise use a safe word boundary.
        for end_index in range(limit, PHRASE_MIN_WORDS - 1, -1):
            last_word = pending_words[end_index - 1]

            if is_probably_unsafe_end(last_word):
                continue

            if looks_like_asr_fragment(last_word):
                continue

            if is_blocked(end_index):
                continue

            return end_index, "catchup_safe_word"

        return None, "hold_catchup_unsafe_end"

    # 1. Short sentence boundary inside first 6 words.
    for i, word in enumerate(pending_words[:PHRASE_MAX_WORDS]):
        if word.endswith((".", "!", "?")):
            end_index = i + 1

            # Allow very short complete sentences like "Tervetuloa."
            if not is_blocked(end_index):
                return end_index, "sentence_punctuation"

    # 2. Comma boundary after at least 4 words.
    for i, word in enumerate(pending_words[:PHRASE_MAX_WORDS]):
        end_index = i + 1

        if word.endswith(",") and end_index >= PHRASE_MIN_WORDS:
            if not is_blocked(end_index):
                return end_index, "comma_boundary"

    # 3. Normal phrase chunk: 4–6 words.
    enough_age = pending_age >= PHRASE_MAX_AGE_SEC
    enough_words = len(pending_words) >= PHRASE_MIN_WORDS
    too_many_words = len(pending_words) >= PHRASE_MAX_WORDS

    if enough_words and (enough_age or too_many_words):
        max_end = min(len(pending_words), PHRASE_MAX_WORDS)

        for end_index in range(max_end, PHRASE_MIN_WORDS - 1, -1):
            last_word = pending_words[end_index - 1]

            if is_probably_unsafe_end(last_word):
                continue

            if looks_like_asr_fragment(last_word):
                continue

            if is_blocked(end_index):
                continue

            return end_index, "phrase_chunk"

        return None, "hold_phrase_unsafe_end"

    return None, "hold_no_phrase_chunk"


def translate_exact_segment_with_qwen(
    segment_fi: str,
    history_pairs,
    current_subtitle_line: str = "",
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

    system_prompt = (
        "You are a Finnish-to-English simultaneous subtitle translator. "
        "Append-only rule: previous English words cannot be changed or repeated. "
        "Return JSON only."
    )

    user_prompt = f"""
Previous completed/context chunks:
{context_text}

Current unfinished English subtitle line:
{current_line}

New Finnish words to translate:
{segment_fi}

Return JSON only:
{{
  "consume_fi": "exact prefix copied from New Finnish words, or empty",
  "translation": "ONLY the next English words to append, or empty",
  "mode": "complete_chunk | open_partial | reject"
}}

Rules:
- Translate using the previous context and current English line.
- Output only new English words. Do not repeat the current English line. 
- consume_fi must be copied from the START of New Finnish words.
- Prefer natural spoken English over literal word-by-word translation.
- Treat the Finnish input as live ASR, not a clean transcript.
- If the ASR contains repeated variants, false starts, or immediate self-corrections, translate the intended meaning once.
- Do not translate every repeated ASR alternative literally.
- If the speaker appears to restart a phrase, prefer the later clearer version.
- If a word looks like a proper name, keep it as a name instead of translating it into a country or meaning.
- For titles and roles, use natural English word order when clear, but do not invent missing names.
- You may add small punctuation such as commas when needed for readable English.
- If these Finnish words are unsafe without more context, return reject.
- It is okay to output short natural fragments.
- Never start translation with "...".
- Avoid ending with broken fragments like "in all", "of", "to", "and", "that".

Examples:
Current line: (empty)
New Finnish words: Resilienssi on
JSON: {{"consume_fi":"Resilienssi on","translation":"Resilience is","mode":"open_partial"}}

Current line: Resilience is
New Finnish words: tämän hetken suosikkisanoja
JSON: {{"consume_fi":"tämän hetken suosikkisanoja","translation":"one of today's buzzwords","mode":"open_partial"}}

Current line: In the digital sector, resilience means...
New Finnish words: pysyvätkö meillä digitaaliset
JSON: {{"consume_fi":"pysyvätkö meillä digitaaliset","translation":"whether our digital","mode":"open_partial"}}

New Finnish words: ja kun näin
JSON: {{"consume_fi":"","translation":"","mode":"reject"}}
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

        consume_fi = str(parsed.get("consume_fi", "")).strip()
        translation = sanitize_qwen_translation(
            str(parsed.get("translation", "")).strip()
        )
        mode = str(parsed.get("mode", "reject")).strip()

        allowed_modes = {"complete_chunk", "open_partial", "reject"}

        if mode not in allowed_modes:
            mode = "reject"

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
        }

    except Exception as e:
        print("[qwen error]", e)
        return {"consume_fi": "", "translation": "", "mode": "reject"}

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

def choose_adaptive_segment(pending_words: list[str]) -> tuple[str, str]:
    """
    Disabled.

    We removed the adaptive catch-up logic that sent long chunks when
    pending_words became large. The live loop must use choose_segment_end()
    instead, so chunking stays in the old 2-3 word micro mode while keeping
    the existing Qwen consume_fi prefix rule.
    """
    raise RuntimeError(
        "choose_adaptive_segment is disabled. Use choose_segment_end instead."
    )

def is_sentence_end(word: str) -> bool:
    return word.endswith(".") or word.endswith("?") or word.endswith("!")

def is_comma_end(word: str) -> bool:
    return word.endswith(",")

def clean_word(word: str) -> str:
    return word.lower().strip(",!?;:...")

UNSAFE_END_WORDS = {
    "ja",
    "että",
    "kuin",
    "tämän",
    "sitä",
    "myös",
    "vain",
    "vai",
    "niin",
}

def is_safe_end_word(word: str) -> bool:
    cleaned = clean_word(word)
    return cleaned not in UNSAFE_END_WORDS

def choose_normal_micro_segment(pending_words: list[str]) -> tuple[str,str]:
    n=len(pending_words)

    if n<3:
        return "", "hold_too_few_words"
    
    end = min(n, 3)

    last_word = pending_words[end - 1]
    if is_safe_end_word(last_word):
        return " ".join(pending_words[:end]), "normal_micro"

    return "", "hold_unsafe_end"

def choose_catchup_segment(
    pending_words: list[str],
    max_words: int,
    reason: str,
) -> tuple[str, str]:
    limit = min(len(pending_words), max_words)

    # 1. Prefer comma boundary.
    for i in range(limit, 4, -1):
        word = pending_words[i - 1]

        if is_comma_end(word):
            segment_fi = detokenize(pending_words[:i])
            return segment_fi, reason + "_comma"

    # 2. Use sentence boundary only if it is not too huge.
    for i in range(limit, 4, -1):
        word = pending_words[i - 1]

        if is_sentence_end(word):
            segment_fi = detokenize(pending_words[:i])
            return segment_fi, reason + "_sentence"

    # 3. Otherwise cut at a safe word.
    for i in range(limit, 4, -1):
        word = pending_words[i - 1]

        if is_safe_end_word(word):
            segment_fi = detokenize(pending_words[:i])
            return segment_fi, reason + "_safe_word"

    return "", reason + "_hold"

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

    committed_words = []
    last_committed_end_time = 0.0

    pending_start_word_index = 0
    pending_open_time = None

    translation_history = []
    current_subtitle_line = ""

    last_processed_sample_count = -1
    last_rejected_segment_fi = None
    prefix_repair_state = {"key": None, "words": None}
    last_audio_time_seen = 0.0

    turn_start_gate_active = True
    turn_start_state = {
        "last_norm": "",
        "confirm_count": 0,
    }

    def try_submit_next_segment(current_audio_time: float, trigger: str) -> bool:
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

        print("[SEGMENT_FI]", segment_fi)

        if (
            segment_fi == last_rejected_segment_fi
            and segment_reason != "sentence_punctuation"
        ):
            print("[SEGMENT_SKIP_PREVIOUSLY_REJECTED]", segment_fi)
            return False

        segment_wait_audio = max(0.0, effective_audio_time - pending_open_time)

        print(f"[SEGMENT_WAIT_AUDIO] {segment_wait_audio:.2f}s")

        request_id = next_translation_request_id()

        request = {
            "id": request_id,
            "segment_fi": segment_fi,
            "segment_reason": segment_reason,
            "segment_wait_audio": segment_wait_audio,
            "created_audio_time": effective_audio_time,
            "pending_start_index": pending_start_word_index,
            "history_pairs": list(translation_history),
            "current_subtitle_line": current_subtitle_line,
        }

        submitted = submit_translation_request(request)

        if submitted:
            print(
                f"[ASYNC_QWEN_SUBMIT] id={request_id} "
                f"trigger={trigger} "
                f"reason={segment_reason} "
                f"segment={segment_fi}"
            )
            return True

        print("[ASYNC_QWEN_BUSY_SKIP]", segment_fi)
        return False

    def apply_translation_result(result: dict):
        nonlocal pending_start_word_index
        nonlocal pending_open_time
        nonlocal translation_history
        nonlocal current_subtitle_line
        nonlocal last_rejected_segment_fi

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

            send_translation_to_ui(translation_en)
            send_bilinguala_to_ui(consumed_fi, translation_en)
            send_subtitles_to_ui(current_subtitle_line)

            translation_history.append((consumed_fi, translation_en))
            translation_history = translation_history[-MAX_CONTEXT_PAIRS:]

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
                # Do NOT reset pending_open_time here if it already exists.
                # The remaining pending words may already be old.
                if pending_open_time is None:
                    pending_open_time = last_audio_time_seen

                # Key fix:
                # Qwen finishing should immediately feed the next ready segment.
                try_submit_next_segment(
                    last_audio_time_seen,
                    trigger="after_qwen_result",
                )
            else:
                pending_open_time = None

            return

        if consume_end is None and consume_fi:
            print("[ASYNC_QWEN_STALE_RESULT_DISCARDED]", consume_fi)

            # The ASR changed while Qwen was translating.
            # That is okay. Try again from the newest pending text.
            try_submit_next_segment(
                last_audio_time_seen,
                trigger="after_stale_qwen_result",
            )
            return

        print("[SEGMENT_REJECTED_BY_QWEN] empty translation")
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

        pending_has_text = pending_start_word_index < len(committed_words)

        if recent_rms < MIN_RECENT_AUDIO_RMS and not pending_has_text:
            print(f"[AUDIO_GATE] skip recent silence rms={recent_rms:.5f}")
            continue

        window_start_time = max(
            0.0,
            current_audio_time - (len(audio_window) / 16000.0),
        )

        commit_before_time = current_audio_time - SAFETY_DELAY

        raw_text, words = transcribe_window(model, audio_window)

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

        if recent_rms < MIN_RECENT_AUDIO_RMS and is_common_silence_hallucination(raw_text):
            print("[SKIP] silence hallucination:", raw_text)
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


        new_words = []

        for item in words:
            word = item["word"]

            abs_end = window_start_time + item["end"]

            if abs_end <= last_committed_end_time:
                continue

            if abs_end > commit_before_time:
                continue

            if word.startswith("-"):
                if new_words:
                    new_words[-1] = new_words[-1] + word
                elif committed_words:
                    committed_words[-1] = committed_words[-1] + word

                last_committed_end_time = abs_end
                continue

            add_word_smart(committed_words, new_words, word)
            last_committed_end_time = abs_end

        if new_words:
            committed_words.extend(new_words)

        prefix_changed = repair_pending_prefix_from_raw(
            committed_words,
            pending_start_word_index,
            raw_text,
            prefix_repair_state,
        )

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

            try_submit_next_segment(
                current_audio_time,
                trigger="asr_commit",
            )

        else:
            print("[COMMIT]")


async def main_async():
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
