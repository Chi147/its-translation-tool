import asyncio
import json
import re
from typing import Optional

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from faster_whisper import WhisperModel
from transformers import MarianMTModel, MarianTokenizer


app = FastAPI()

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2

# Silence-based segmentation settings
MIN_SEGMENT_SECONDS = 2.0
MAX_SEGMENT_SECONDS = 12.0
SILENCE_SECONDS = 1.5
PRE_SPEECH_SECONDS = 0.25


MIN_SEGMENT_BYTES = int(SAMPLE_RATE * BYTES_PER_SAMPLE * MIN_SEGMENT_SECONDS)
MAX_SEGMENT_BYTES = int(SAMPLE_RATE * BYTES_PER_SAMPLE * MAX_SEGMENT_SECONDS)
SILENCE_BYTES = int(SAMPLE_RATE * BYTES_PER_SAMPLE * SILENCE_SECONDS)
PRE_SPEECH_BYTES = int(SAMPLE_RATE * BYTES_PER_SAMPLE * PRE_SPEECH_SECONDS)

# Ignore very quiet audio
MIN_RMS = 500

SOURCE_LANGUAGE = "fi"
STT_MODEL_NAME = "large-v3"
TRANSLATION_MODEL_NAME = "Helsinki-NLP/opus-mt-tc-big-fi-en"

device = "cuda" if torch.cuda.is_available() else "cpu"
compute_type = "float16" if device == "cuda" else "int8"

stt_model: Optional[WhisperModel] = None
translator_tokenizer = None
translator_model = None

# Prevent multiple Whisper jobs from using the model at the same time
inference_lock = asyncio.Lock()

def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def word_key(word: str) -> str:
    return re.sub(r"[^a-zA-ZåäöÅÄÖ0-9]", "", word.lower())


def remove_repeated_prefix(previous: str, current: str) -> str:
    previous_words = normalize_text(previous).split()
    current_words = normalize_text(current).split()

    if not previous_words or not current_words:
        return current

    previous_keys = [word_key(w) for w in previous_words]
    current_keys = [word_key(w) for w in current_words]

    max_overlap = min(len(previous_keys), len(current_keys), 10)

    for n in range(max_overlap, 0, -1):
        if previous_keys[-n:] == current_keys[:n]:
            return " ".join(current_words[n:]).strip()

    return current

def last_word_key(text: str) -> str:
    words = normalize_text(text).strip(" .,!?:;…").split()

    if not words:
        return ""

    return word_key(words[-1])


def pending_strongly_needs_continuation(pending: str) -> bool:
    last_word = last_word_key(pending)

    # These words usually really need the next phrase.
    strong_connectors = {
        "että",
        "kun",
        "koska",
        "jos",
        "jotta",
        "vaikka",
        "kuin",
        "jossa",
        "johon",
        "jonka",
        "joka",
        "mikä",
        "missä",
    }

    return last_word in strong_connectors


def safe_merge_pending_with_current(pending: str, current: str):
    pending = normalize_text(pending).strip(" .…")
    current = normalize_text(current).strip()

    if not pending:
        return current, False

    if not current:
        return pending, False

    pending_words = pending.split()
    current_words = current.split()

    pending_keys = [word_key(w) for w in pending_words]
    current_keys = [word_key(w) for w in current_words]

    # Case 1: current already contains the pending phrase at the start.
    # Example:
    # pending: "Mun nimi on Päivi ja tää on Baxter ja mä asun"
    # current: "Mun nimi on Päivi ja tää on Baxter ja mä asun New Yorkissa."
    if len(current_keys) >= len(pending_keys):
        if current_keys[:len(pending_keys)] == pending_keys:
            return current, True

    # Case 2: end of pending overlaps with start of current.
    max_overlap = min(len(pending_keys), len(current_keys), 10)

    for n in range(max_overlap, 0, -1):
        if pending_keys[-n:] == current_keys[:n]:
            # Require stronger overlap unless the overlap word is long.
            if n >= 2 or len(pending_keys[-1]) >= 5:
                merged_words = pending_words + current_words[n:]
                return " ".join(merged_words).strip(), True

    # Case 3: pending ends with a strong connector like "että".
    # Example:
    # pending: "Toivon, että"
    # current: "kaikki menee hyvin."
    if pending_strongly_needs_continuation(pending):
        return f"{pending} {current}".strip(), True

    # Otherwise do not merge. This prevents bad joins like:
    # "Näytän väsyneeltä, mutta" + "Yleinen nopeus on parempi."
    return current, False


def split_stable_and_pending(text: str):
    text = normalize_text(text).replace("...", "…").strip()

    if not text:
        return "", ""

    # Find the last clear sentence-ending punctuation.
    last_sentence_end = -1

    for i, char in enumerate(text):
        if char in ".!?":
            last_sentence_end = i + 1

    # If there is no complete sentence yet, keep everything pending.
    if last_sentence_end == -1:
        return "", text.strip(" .…")

    # Stable = completed sentence(s)
    stable = text[:last_sentence_end].strip()

    # Pending = unfinished tail after the last sentence end
    pending = text[last_sentence_end:].strip(" .…")

    return stable, pending


def is_bad_transcript(text: str) -> bool:
    text = text.strip()

    if not text:
        return True

    symbol_count = sum(1 for c in text if c in ".…- ")
    if symbol_count / max(len(text), 1) > 0.6:
        return True

    compressed = re.sub(r"[-\s]+", "", text.lower())
    if re.search(r"([a-zåäö])\1{8,}", compressed):
        return True

    words = text.split()
    if len(words) == 1 and len(text) > 40:
        return True

    return False

def split_sentences(text: str):
    text = normalize_text(text)

    # Split into sentence-like parts while keeping punctuation.
    sentences = re.findall(r"[^.!?]+[.!?]?", text)

    cleaned = []
    for sentence in sentences:
        sentence = sentence.strip()
        if sentence:
            cleaned.append(sentence)

    return cleaned


def translate_one_sentence(text: str) -> str:
    inputs = translator_tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=256,
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output = translator_model.generate(
            **inputs,
            max_length=80,
            num_beams=4,
            early_stopping=True,
        )

    return translator_tokenizer.decode(output[0], skip_special_tokens=True)


def translate_fi_to_en(text: str) -> str:
    sentences = split_sentences(text)

    translations = []
    for sentence in sentences:
        translated = translate_one_sentence(sentence)
        if translated:
            translations.append(translated)

    return " ".join(translations)


def pcm16_bytes_to_float32(pcm_bytes: bytes) -> np.ndarray:
    audio_i16 = np.frombuffer(pcm_bytes, dtype=np.int16)
    return audio_i16.astype(np.float32) / 32768.0


def audio_rms(audio_float: np.ndarray) -> float:
    if audio_float.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio_float ** 2)) * 32768.0)


def transcribe_and_translate(pcm_bytes: bytes):
    audio_float = pcm16_bytes_to_float32(pcm_bytes)
    rms = audio_rms(audio_float)

    if audio_float.size < SAMPLE_RATE * 0.5:
        return None

    if rms < MIN_RMS:
        return None

    segments, info = stt_model.transcribe(
        audio_float,
        language=SOURCE_LANGUAGE,
        beam_size=5,
        vad_filter=False,
        condition_on_previous_text=False,
        temperature=0.0,
        no_speech_threshold=0.6,
    )

    fi_text = normalize_text(" ".join(segment.text.strip() for segment in segments))

    if is_bad_transcript(fi_text):
        return None

    return {
        "type": "subtitle",
        "fi": fi_text,
        "en": "",
        "rms": round(rms, 1),
    }


@app.on_event("startup")
def startup():
    global stt_model, translator_tokenizer, translator_model

    print("Loading faster-whisper model...", flush=True)
    stt_model = WhisperModel(
        STT_MODEL_NAME,
        device=device,
        compute_type=compute_type,
    )

    print("Loading Finnish -> English translation model...", flush=True)
    translator_tokenizer = MarianTokenizer.from_pretrained(TRANSLATION_MODEL_NAME)
    translator_model = MarianMTModel.from_pretrained(TRANSLATION_MODEL_NAME)

    if device == "cuda":
        translator_model = translator_model.to("cuda")

    translator_model.eval()

    print("Chunk server ready.", flush=True)


@app.get("/")
def index():
    return FileResponse("static/index.html")

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("Browser connected.", flush=True)

    current_segment = bytearray()
    pre_speech_buffer = bytearray()
    silence_buffer = bytearray()

    last_output_fi = ""
    pending_fi = ""
    pending_chunks = 0
    chunk_counter = 0
    speech_active = False

    async def process_chunk(chunk_bytes: bytes, reason: str):
        nonlocal last_output_fi, pending_fi, pending_chunks

        async with inference_lock:
            result = await asyncio.to_thread(transcribe_and_translate, chunk_bytes)

        if result is None:
            return

        raw_fi = normalize_text(result["fi"])

        if is_bad_transcript(raw_fi):
            return

        # Remove direct overlap with the last displayed subtitle.
        raw_fi = remove_repeated_prefix(last_output_fi, raw_fi)

        # Merge unfinished previous text only if it clearly belongs together.
        if pending_fi:
            merged_fi, used_pending = safe_merge_pending_with_current(pending_fi, raw_fi)

            if used_pending:
                pending_fi = ""
            else:
                if pending_fi.strip():
                    print(f"\nDROPPED UNMATCHED PENDING FI: {pending_fi}", flush=True)
                pending_fi = ""
        else:
            merged_fi = raw_fi

        # Split into complete text and unfinished pending text.
        stable_fi, new_pending = split_stable_and_pending(merged_fi)
        pending_fi = new_pending

        if not stable_fi and reason == "max":
            stable_fi = merged_fi
            pending_fi = ""
            pending_chunks += 1

            if pending_fi.strip():
                print(f"\nPENDING FI: {pending_fi}", flush=True)

            # Do not keep unfinished text forever.
            if pending_chunks >= 2:
                if pending_fi.strip():
                    print(f"\nDROPPED OLD PENDING FI: {pending_fi}", flush=True)
                pending_fi = ""
                pending_chunks = 0

            if reason == "flush" and pending_fi.strip() and not is_bad_transcript(pending_fi):
                stable_fi = pending_fi
                pending_fi = ""
                pending_chunks = 0
            else:
                return

        stable_fi = remove_repeated_prefix(last_output_fi, stable_fi)

        if not stable_fi or is_bad_transcript(stable_fi):
            return

        last_output_fi = stable_fi
        pending_chunks = 0

        en_text = translate_fi_to_en(stable_fi)

        result["fi"] = stable_fi
        result["en"] = en_text
        result["start_time"] = reason

        print(f"\nFI: {result['fi']}", flush=True)
        print(f"EN: {result['en']}", flush=True)
        print(f"RMS: {result['rms']} | reason: {reason}", flush=True)

        await websocket.send_text(json.dumps(result, ensure_ascii=False))

    async def finalize_segment(reason: str):
        nonlocal current_segment, silence_buffer, speech_active

        if len(current_segment) < MIN_SEGMENT_BYTES:
            current_segment.clear()
            silence_buffer.clear()
            speech_active = False
            return

        segment = bytes(current_segment)

        current_segment.clear()
        silence_buffer.clear()
        speech_active = False

        await process_chunk(segment, reason)

    try:
        while True:
            message = await websocket.receive()

            if message["type"] == "websocket.disconnect":
                break

            if message.get("bytes") is not None:
                audio_chunk = message["bytes"]
                chunk_counter += 1

                audio_float = pcm16_bytes_to_float32(audio_chunk)
                rms = audio_rms(audio_float)

                if chunk_counter % 100 == 0:
                    print(
                        f"Receiving audio... rms={rms:.1f}, "
                        f"segment={len(current_segment)} bytes, "
                        f"silence={len(silence_buffer)} bytes",
                        flush=True,
                    )

                if rms >= MIN_RMS:
                    # Speech or loud audio detected.
                    if not speech_active:
                        speech_active = True

                        # Add a tiny bit of audio before speech started,
                        # so the first word is not cut off.
                        current_segment.extend(pre_speech_buffer)
                        pre_speech_buffer.clear()

                    current_segment.extend(audio_chunk)
                    silence_buffer.clear()

                    # If the speaker talks for too long without pausing,
                    # force a transcription.
                    if len(current_segment) >= MAX_SEGMENT_BYTES:
                        await finalize_segment("max")

                else:
                    # Quiet audio / silence.
                    if speech_active:
                        current_segment.extend(audio_chunk)
                        silence_buffer.extend(audio_chunk)

                        # If enough silence has happened after speech,
                        # finalize the segment.
                        if len(silence_buffer) >= SILENCE_BYTES:
                            await finalize_segment("silence")

                    else:
                        # Keep a small pre-speech buffer while waiting.
                        pre_speech_buffer.extend(audio_chunk)

                        if len(pre_speech_buffer) > PRE_SPEECH_BYTES:
                            del pre_speech_buffer[:-PRE_SPEECH_BYTES]

            elif message.get("text") is not None:
                try:
                    data = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue

                if data.get("type") == "flush":
                    if len(current_segment) >= MIN_SEGMENT_BYTES:
                        await finalize_segment("flush")
                    else:
                        current_segment.clear()
                        silence_buffer.clear()
                        speech_active = False

    except WebSocketDisconnect:
        pass
    finally:
        print("Browser disconnected.", flush=True)


if __name__ == "__main__":
    uvicorn.run(
        "browser_chunk_server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
    )
