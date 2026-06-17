import sys
import time
import re
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
import json
import urllib.request

#global
MODEL_NAME = "large-v3"
LANGUAGE = "fi"

STEP_SEC = 0.75          # how often we ask Whisper
WINDOW_SEC = 8.0        # how much recent audio Whisper can see
SAFETY_DELAY = 2.0     # do not commit words from the newest 2.0 second

OLLAMA_URL = "http://localhost:11434/api/chat"
QWEN_MODEL = "qwen3.6:27b"
MAX_CONTEXT_PAIRS = 6

SUBTITLE_MAX_CHARS = 84
MIN_PENDING_WORDS_FOR_QWEN = 4

PENDING_MAX_AGE_SEC = 1.2
PENDING_MAX_WORDS = 8

MIN_SEGMENT_WORDS = 4
LOOKAHEAD_WORDS = 1

TIMEOUT_CANDIDATE_AGE_SEC = 2.5
TIMEOUT_CANDIDATE_MIN_WORDS = 8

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

def join_text(a: str, b: str) -> str:
    a = (a or "").strip()
    b = (b or "").strip()

    if not a:
        return b

    if not b:
        return a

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


def choose_segment_end(pending_words, pending_age: float):
    """
    Decide how many pending Finnish words are safe to send to Qwen.

    Returns:
        (segment_end, reason)

        segment_end = int or None
        reason = string explaining the decision
    """

    if not pending_words:
        return None, "empty"

    # 1. Hard sentence boundary.
    for i, word in enumerate(pending_words):
        if word.endswith((".", "!", "?")):
            return i + 1, "sentence_punctuation"

    # 2. Comma boundary.
    for i, word in enumerate(pending_words):
        if word.endswith(",") and i + 1 >= MIN_SEGMENT_WORDS:
            return i + 1, "comma_boundary"

    # 3. Conjunction boundary.
    # Cut BEFORE the conjunction.
    boundary_words = {"ja", "mutta", "koska", "joten"}

    for i in range(MIN_SEGMENT_WORDS, len(pending_words)):
        clean = normalize_word(pending_words[i])

        if clean in boundary_words:
            return i, f"before_conjunction_{clean}"

    # 4. Timeout candidate.
    # This does NOT force subtitle output.
    # It only asks Qwen: "Is this exact pending segment safe to translate now?"
    if (
        pending_age >= TIMEOUT_CANDIDATE_AGE_SEC
        and len(pending_words) >= TIMEOUT_CANDIDATE_MIN_WORDS
    ):
        # Avoid obvious unfinished endings.
        last_word = pending_words[-1]

        if not is_probably_unsafe_end(last_word):
            return len(pending_words), "timeout_candidate"

        return None, "hold_timeout_candidate_unsafe_end"

    # 5. Hold.
    return None, "hold_no_safe_boundary"


def translate_exact_segment_with_qwen(segment_fi: str, history_pairs) -> str:
    """
    Translate exactly the Finnish segment selected by the app.
    Qwen does not decide what Finnish is consumed.
    """

    context_lines = []

    for fi, en in history_pairs[-MAX_CONTEXT_PAIRS:]:
        context_lines.append(f"FI: {fi}")
        context_lines.append(f"EN: {en}")

    context_text = "\n".join(context_lines).strip()

    system_prompt = (
        "You are a real-time Finnish-to-English subtitle translator.\n"
        "Translate only the given Finnish segment.\n"
        "Do not translate future meaning that is not present in the segment.\n"
        "Use previous context only for understanding pronouns and terminology.\n"
        "Do not repeat previous subtitles.\n"
        "Return only valid JSON.\n"
    )

    user_prompt = f"""
Previous translated context:
{context_text if context_text else "(none)"}

Finnish segment to translate:
{segment_fi}

Return JSON only:
{{
  "translation": "<natural English subtitle translation, or empty string if the segment is too incomplete>"
}}

Rules:
- Translate only the Finnish segment shown above.
- Do not add information from future words.
- Output must be append-only safe.
- If the Finnish segment is grammatically incomplete, return an empty string.
- If the Finnish segment seems to require following words to make a natural English translation, return an empty string.
- If the segment ends with an unfinished comparison, quantity, connector, or modifier, return an empty string.
- Do not translate a partial meaning that would likely need correction later.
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
            "num_predict": 100,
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
            return ""

        return str(parsed.get("translation", "")).strip()

    except Exception as e:
        print("[qwen error]", e)
        return ""


def should_finalize_subtitle_line(line: str) -> bool:
    line = line.strip()

    if not line:
        return False

    if line.endswith((".", "!", "?")):
        return True

    if len(line) >= SUBTITLE_MAX_CHARS:
        return True

    return False

def main():
    if len(sys.argv) < 2:
        print("Usage: python experiments/streaming_fw_file_test.py path/to/audio.wav")
        sys.exit(1)

    wav_path = sys.argv[1]

    print("[load] reading:", wav_path)
    audio, sr = sf.read(wav_path)

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != 16000:
        raise ValueError(f"Please convert audio to 16kHz first. Current sample rate: {sr}")

    audio = audio.astype(np.float32)

    print("[model] loading Faster-Whisper:", MODEL_NAME)
    model = WhisperModel(
        MODEL_NAME,
        device="cuda",
        compute_type="float16",
    )

    step_samples = int(STEP_SEC * sr)
    window_samples = int(WINDOW_SEC * sr)

    committed_words = []
    last_committed_end_time = 0.0

    pending_start_word_index = 0
    pending_open_time = None

    translation_history = []
    current_subtitle_line = ""
    
    print("[qwen warmup]")
    _ = translate_exact_segment_with_qwen("Hei.", [])
    print("[qwen warmup done]")

    print("\n[start timestamp-based streaming simulation]\n")

    for end_sample in range(step_samples, len(audio), step_samples):
        start_sample = max(0, end_sample - window_samples)

        window_start_time = start_sample / sr
        current_audio_time = end_sample / sr
        commit_before_time = current_audio_time - SAFETY_DELAY

        audio_window = audio[start_sample:end_sample]

        raw_text, words = transcribe_window(model, audio_window)

        print("\n---")
        print(f"[time] {current_audio_time:.1f}s")
        print("[raw window]", raw_text)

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
            abs_start = window_start_time + item["start"]
            abs_end = window_start_time + item["end"]

            # Already committed this time region.
            if abs_end <= last_committed_end_time:
                continue

            # Too close to the live edge; wait for more context.
            if abs_end > commit_before_time:
                continue

            #Avoid broken continuation pieces
            #These should be joined with the previous word, not committed alone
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

        punct_changed = patch_pending_punctuation_from_raw(
            committed_words,
            pending_start_word_index,
            raw_text,
        )

        if new_words or punct_changed:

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

            segment_end, segment_reason = choose_segment_end(pending_words, pending_age)

            print(
                f"[SEGMENT_DECISION] reason={segment_reason} "
                f"pending_age={pending_age:.2f}s "
                f"pending_words={len(pending_words)}"
            )

            if segment_end is not None:
                segment_words = pending_words[:segment_end]
                segment_fi = detokenize(segment_words)

                print("[SEGMENT_FI]", segment_fi)

                segment_wait_audio = (
                    current_audio_time - pending_open_time
                    if pending_open_time is not None
                    else 0.0
                )

                print(f"[SEGMENT_WAIT_AUDIO] {segment_wait_audio:.2f}s")

                qwen_start = time.perf_counter()

                translation_en = translate_exact_segment_with_qwen(
                    segment_fi,
                    translation_history,
                )

                qwen_wall_time = time.perf_counter() - qwen_start

                print(f"[QWEN_WALL_TIME] {qwen_wall_time:.2f}s")
                print(f"[APPROX_TOTAL_DELAY] {segment_wait_audio + SAFETY_DELAY + qwen_wall_time:.2f}s")
                print("[QWEN_TRANSLATION]", translation_en)

                if translation_en:
                    current_subtitle_line = join_text(current_subtitle_line, translation_en)

                    print("[SUBTITLE_APPEND]", translation_en)
                    print("[SUBTITLE_LINE]", current_subtitle_line)

                    translation_history.append((segment_fi, translation_en))
                    translation_history = translation_history[-MAX_CONTEXT_PAIRS:]

                    pending_start_word_index += segment_end

                    pending_words_after = committed_words[pending_start_word_index:]
                    pending_fi_after = detokenize(pending_words_after)

                    print("[PENDING_FI_AFTER_SEGMENT]", pending_fi_after)

                    if pending_fi_after:
                        pending_open_time = current_audio_time
                    else:
                        pending_open_time = None

                    if should_finalize_subtitle_line(current_subtitle_line):
                        print("[SUBTITLE_FINAL]", current_subtitle_line)
                        current_subtitle_line = ""
                else:
                    print("[SEGMENT_REJECTED_BY_QWEN] empty translation")

        else:
            print("[COMMIT]")

        # Simulate realtime speed.
        # Comment this out if you want the test to run faster.
        time.sleep(STEP_SEC)


if __name__ == "__main__":
    main()