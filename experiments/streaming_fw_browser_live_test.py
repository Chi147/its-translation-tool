import time
import re
import numpy as np
from faster_whisper import WhisperModel
import json
import urllib.request
import asyncio
import threading
import websockets
from collections import deque
from scipy.signal import resample

#global

BROWSER_DATA_PORT = 8888
BROWSER_CONTROL_PORT = 6006

audio_lock = threading.Lock()
audio_chunks = deque()
total_samples_seen = 0

MODEL_NAME = "large-v3"
LANGUAGE = "fi"

STEP_SEC = 0.75          # how often we ask Whisper
WINDOW_SEC = 8.0        # how much recent audio Whisper can see
SAFETY_DELAY = 1.0     # do not commit words from the newest 2.0 second

OLLAMA_URL = "http://localhost:11434/api/chat"
QWEN_MODEL = "qwen3.6:27b"
MAX_CONTEXT_PAIRS = 4

SUBTITLE_MAX_CHARS = 84

MIN_SEGMENT_WORDS = 4
LOOKAHEAD_WORDS = 1

TIMEOUT_CANDIDATE_AGE_SEC = 1.5
TIMEOUT_CANDIDATE_MIN_WORDS = 6
RECENT_AUDIO_SEC = 0.75
MIN_RECENT_AUDIO_RMS = 0.008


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
    Decide how many pending Finnish words are safe to send to Qwen.

    Important:
    - "ja" is NOT used as an early boundary anymore.
      It often belongs to lists:
          kokonaisturvallisuus ja huoltovarmuus
    - If Qwen already rejected a segment, do not keep choosing that same
      rejected segment again.
    """

    if not pending_words:
        return None, "empty"

    blocked_any = False

    def is_blocked(end_index: int) -> bool:
        nonlocal blocked_any

        if not blocked_segment_fi:
            return False

        candidate = detokenize(pending_words[:end_index])

        if candidate == blocked_segment_fi:
            blocked_any = True
            return True

        return False

    # 1. Hard sentence boundary.
    for i, word in enumerate(pending_words):
        if word.endswith((".", "!", "?")):
            return i + 1, "sentence_punctuation"

    # 2. Comma boundary.
    for i, word in enumerate(pending_words):
        if word.endswith(",") and i + 1 >= MIN_SEGMENT_WORDS:
            end_index = i + 1

            if is_blocked(end_index):
                continue

            return end_index, "comma_boundary"

    # 3. Strong conjunction boundary.
    # "ja" removed intentionally.
    boundary_words = {"mutta", "koska", "joten"}

    for i in range(MIN_SEGMENT_WORDS, len(pending_words)):
        clean = normalize_word(pending_words[i])

        if clean in boundary_words:
            end_index = i

            if is_blocked(end_index):
                continue

            return end_index, f"before_conjunction_{clean}"

    # 4. Timeout candidate.
    if (
        pending_age >= TIMEOUT_CANDIDATE_AGE_SEC
        and len(pending_words) >= TIMEOUT_CANDIDATE_MIN_WORDS
    ):
        last_word = pending_words[-1]

        if not is_probably_unsafe_end(last_word):
            end_index = len(pending_words)

            if not is_blocked(end_index):
                return end_index, "timeout_candidate"

        return None, "hold_timeout_candidate_unsafe_end"

    if blocked_any:
        return None, "hold_rejected_boundary_blocked"

    return None, "hold_no_safe_boundary"


def translate_exact_segment_with_qwen(segment_fi: str, history_pairs) -> dict:
    """
    Qwen safe-prefix translator.

    Input:
        segment_fi = pending Finnish candidate chosen by the app.

    Output JSON:
        consume_fi   = exact Finnish prefix to consume now
        translation  = English subtitle text
        mode         = complete_chunk | open_partial | reject

    The app later validates consume_fi before accepting it.
    """

    context_lines = []

    for fi, en in history_pairs[-MAX_CONTEXT_PAIRS:]:
        context_lines.append(f"FI: {fi}")
        context_lines.append(f"EN: {en}")

    context_text = "\n".join(context_lines).strip() or "(none)"

    system_prompt = (
        "You translate Finnish to English for live append-only subtitles. "
        "Previous English cannot be rewritten. "
        "Choose a safe Finnish prefix from the pending candidate and return JSON only."
    )

    user_prompt = f"""
Previous translated context:
{context_text}

Pending Finnish candidate:
{segment_fi}

Return JSON only:
{{
  "consume_fi": "exact prefix copied from the pending Finnish, or empty",
  "translation": "English subtitle, or empty",
  "mode": "complete_chunk | open_partial | reject"
}}

Rules:
- consume_fi must be copied from the START of the pending Finnish candidate.
- You may consume a shorter safe prefix; do not force the full candidate.
- complete_chunk = stable complete clause/sentence/list item.
- open_partial = unfinished but append-safe English prefix.
- reject = no safe prefix yet.
- Never output English that may need rewriting after more Finnish arrives.
- Do not start translation with "...".
- Do not end translation with broken English fragments like "in all", "of", "for", "to", "and", "or", "that".
- If the pending Finnish ends with a broken word, consume only the safe prefix before it.
- Correct obvious Finnish ASR mistakes only when the meaning is clear.

Examples:
Pending: Resilienssi on tämän hetken suosikkisanoja samalla tavalla kuin kokonaisturvallisuus huoltov
JSON: {{"consume_fi":"Resilienssi on tämän hetken suosikkisanoja","translation":"Resilience is one of the buzzwords of the moment.","mode":"complete_chunk"}}

Pending: Digialalla resilienssi tarkoittaa sitä,
JSON: {{"consume_fi":"Digialalla resilienssi tarkoittaa sitä,","translation":"In the digital sector, resilience means...","mode":"open_partial"}}

Pending: Kun pankki toimii, verkot kestää,
JSON: {{"consume_fi":"Kun pankki toimii, verkot kestää,","translation":"When the bank is working and the networks hold up,","mode":"open_partial"}}

Pending: ja kun näin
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
            "num_predict": 120,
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
        with urllib.request.urlopen(req, timeout=10) as resp:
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

    print("\n[start LIVE browser microphone streaming test]")
    print("Open the browser UI and speak Finnish. Press Ctrl+C to stop.\n")

    while True:
        time.sleep(STEP_SEC)

        with audio_lock:
            if not audio_chunks:
                continue

            sample_count = total_samples_seen
            audio_buffer = np.concatenate(list(audio_chunks))
            current_audio_time = sample_count / 16000.0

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

        # If the newest audio is silence and there is no pending text waiting,
        # do not even ask Whisper. This prevents silence hallucinations.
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

        if recent_rms < MIN_RECENT_AUDIO_RMS and is_common_silence_hallucination(raw_text):
            print("[SKIP] silence hallucination:", raw_text)
            continue

        if not raw_text:
            print("[COMMIT]")
            continue

        if is_repetition_hallucination(raw_text):
            print("[SKIP] repetition hallucination")
            continue

        new_words = []

        for item in words:
            word = item["word"]

            # Convert word timestamp from window-local time to full-audio time.
            abs_end = window_start_time + item["end"]

            # Already committed this time region.
            if abs_end <= last_committed_end_time:
                continue

            # Too close to the live edge; wait for more context.
            if abs_end > commit_before_time:
                continue

            # Avoid broken continuation pieces.
            # These should be joined with the previous word, not committed alone.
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

            pending_age = (
                current_audio_time - pending_open_time
                if pending_open_time is not None
                else 0.0
            )

            segment_end, segment_reason = choose_segment_end(
                pending_words,
                pending_age,
                last_rejected_segment_fi,
            )

            print(
                f"[SEGMENT_DECISION] reason={segment_reason} "
                f"pending_age={pending_age:.2f}s "
                f"pending_words={len(pending_words)}"
            )

            if segment_end is not None:
                segment_words = pending_words[:segment_end]
                segment_fi = detokenize(segment_words)

                print("[SEGMENT_FI]", segment_fi)

                if (
                    segment_fi == last_rejected_segment_fi
                    and segment_reason != "sentence_punctuation"
                ):
                    print("[SEGMENT_SKIP_PREVIOUSLY_REJECTED]", segment_fi)
                    continue

                segment_wait_audio = (
                    current_audio_time - pending_open_time
                    if pending_open_time is not None
                    else 0.0
                )

                print(f"[SEGMENT_WAIT_AUDIO] {segment_wait_audio:.2f}s")

                qwen_start = time.perf_counter()

                qwen_result = translate_exact_segment_with_qwen(
                    segment_fi,
                    translation_history,
                )

                consume_fi = qwen_result.get("consume_fi", "")
                translation_en = qwen_result.get("translation", "")
                translation_mode = qwen_result.get("mode", "reject")

                consume_end = count_prefix_words_for_consumed_fi(
                    segment_words,
                    consume_fi,
                )

                consume_safe = is_safe_consume_end(
                    segment_words,
                    consume_end,
                    segment_reason,
                )

                qwen_wall_time = time.perf_counter() - qwen_start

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

                    consumed_words = segment_words[:consume_end]
                    consumed_fi = detokenize(consumed_words)

                    print("[SEGMENT_CONSUMED_FI]", consumed_fi)

                    current_subtitle_line = join_text(
                        current_subtitle_line,
                        translation_en,
                    )

                    print("[SUBTITLE_APPEND]", translation_en)
                    print("[SUBTITLE_LINE]", current_subtitle_line)

                    send_translation_to_ui(translation_en)
                    send_bilinguala_to_ui(consumed_fi, translation_en)
                    send_subtitles_to_ui(translation_en)

                    translation_history.append((consumed_fi, translation_en))
                    translation_history = translation_history[-MAX_CONTEXT_PAIRS:]

                    pending_start_word_index += consume_end

                    pending_words_after = committed_words[pending_start_word_index:]
                    pending_fi_after = detokenize(pending_words_after)

                    print("[PENDING_FI_AFTER_SEGMENT]", pending_fi_after)

                    if pending_fi_after:
                        pending_open_time = current_audio_time
                    else:
                        pending_open_time = None

                    if (
                        translation_mode == "complete_chunk"
                        and should_finalize_subtitle_line(current_subtitle_line)
                    ):
                        print("[SUBTITLE_FINAL]", current_subtitle_line)
                        current_subtitle_line = ""

                else:
                    print("[SEGMENT_REJECTED_BY_QWEN] empty translation")
                    last_rejected_segment_fi = segment_fi

                    # If this was already a hard-ended sentence, do not let it block
                    # the live stream forever. Drop it as untranslatable/noise.
                    if segment_reason == "sentence_punctuation":
                        print("[SEGMENT_DROPPED_EMPTY_HARD_BOUNDARY]", segment_fi)

                        pending_start_word_index += segment_end

                        pending_words_after = committed_words[pending_start_word_index:]
                        pending_fi_after = detokenize(pending_words_after)

                        print("[PENDING_FI_AFTER_DROP]", pending_fi_after)

                        if pending_fi_after:
                            pending_open_time = current_audio_time
                        else:
                            pending_open_time = None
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
    duration = chars / 20.0
    return max(1.0, min(3.2, duration))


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
