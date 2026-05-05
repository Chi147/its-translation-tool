import asyncio
import json
import re
from typing import Optional

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from faster_whisper import WhisperModel
from transformers import MarianMTModel, MarianTokenizer


app = FastAPI()

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2

# Fixed chunking settings
CHUNK_SECONDS = 4.0
OVERLAP_SECONDS = 1.0
STEP_SECONDS = CHUNK_SECONDS - OVERLAP_SECONDS

CHUNK_BYTES = int(SAMPLE_RATE * BYTES_PER_SAMPLE * CHUNK_SECONDS)
STEP_BYTES = int(SAMPLE_RATE * BYTES_PER_SAMPLE * STEP_SECONDS)
MIN_FLUSH_BYTES = int(SAMPLE_RATE * BYTES_PER_SAMPLE * 0.7)

# Ignore very quiet chunks
MIN_RMS = 120

SOURCE_LANGUAGE = "fi"
STT_MODEL_NAME = "large-v3"
TRANSLATION_MODEL_NAME = "Helsinki-NLP/opus-mt-fi-en"

device = "cuda" if torch.cuda.is_available() else "cpu"
compute_type = "float16" if device == "cuda" else "int8"

stt_model: Optional[WhisperModel] = None
translator_tokenizer = None
translator_model = None

# Prevent multiple Whisper jobs from using the model at the same time
inference_lock = asyncio.Lock()


HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Chunked Mic Translation</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 40px; max-width: 900px; }
    button { font-size: 18px; padding: 10px 16px; margin-right: 8px; }
    #status { margin-top: 20px; font-weight: bold; }
    .box { margin-top: 20px; padding: 16px; border: 1px solid #ddd; border-radius: 10px; }
    .label { font-size: 13px; color: #666; text-transform: uppercase; }
    .subtitle { font-size: 24px; margin-top: 8px; line-height: 1.35; }
    #log { margin-top: 20px; white-space: pre-wrap; font-family: monospace; font-size: 13px; color: #444; }
  </style>
</head>
<body>
  <h1>Laptop Mic → GPU Server → Translation</h1>
  <button onclick="start()">Start mic</button>
  <button onclick="stop()">Stop</button>
  <div id="status">Not started</div>

  <div class="box">
    <div class="label">Finnish transcription</div>
    <div id="fi" class="subtitle">—</div>
  </div>

  <div class="box">
    <div class="label">English translation</div>
    <div id="en" class="subtitle">—</div>
  </div>

  <div id="log"></div>

<script>
let audioContext = null;
let source = null;
let processor = null;
let socket = null;
let stream = null;

function setStatus(message) {
  document.getElementById("status").textContent = message;
  console.log(message);
}

function addLog(message) {
  const log = document.getElementById("log");
  log.textContent = message + "\\n" + log.textContent;
}

function downsampleBuffer(buffer, inputSampleRate, outputSampleRate) {
  if (outputSampleRate === inputSampleRate) {
    return buffer;
  }

  const sampleRateRatio = inputSampleRate / outputSampleRate;
  const newLength = Math.round(buffer.length / sampleRateRatio);
  const result = new Float32Array(newLength);

  let offsetResult = 0;
  let offsetBuffer = 0;

  while (offsetResult < result.length) {
    const nextOffsetBuffer = Math.round((offsetResult + 1) * sampleRateRatio);
    let accum = 0;
    let count = 0;

    for (let i = offsetBuffer; i < nextOffsetBuffer && i < buffer.length; i++) {
      accum += buffer[i];
      count++;
    }

    result[offsetResult] = accum / count;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }

  return result;
}

function floatTo16BitPCM(float32Array) {
  const buffer = new ArrayBuffer(float32Array.length * 2);
  const view = new DataView(buffer);

  for (let i = 0; i < float32Array.length; i++) {
    let sample = Math.max(-1, Math.min(1, float32Array[i]));
    sample = sample < 0 ? sample * 0x8000 : sample * 0x7FFF;
    view.setInt16(i * 2, sample, true);
  }

  return buffer;
}

async function connectWebSocket() {
  if (socket && socket.readyState === WebSocket.OPEN) {
    return;
  }

  socket = new WebSocket(`ws://${location.host}/ws`);
  socket.binaryType = "arraybuffer";

  socket.onmessage = (event) => {
    const data = JSON.parse(event.data);

    if (data.type === "subtitle") {
      document.getElementById("fi").textContent = data.fi;
      document.getElementById("en").textContent = data.en;
      addLog(`[${data.start_time}] FI: ${data.fi}\\nEN: ${data.en}`);
    }

    if (data.type === "debug") {
      addLog(`DEBUG: ${data.message}`);
    }
  };

  socket.onerror = () => {
    setStatus("WebSocket error");
  };

  socket.onclose = () => {
    setStatus("WebSocket closed");
  };

  await new Promise((resolve, reject) => {
    socket.onopen = resolve;
    socket.onerror = reject;
  });
}

async function start() {
  try {
    if (stream) {
      setStatus("Mic is already streaming.");
      return;
    }

    setStatus("Starting...");
    await connectWebSocket();

    stream = await navigator.mediaDevices.getUserMedia({ audio: true });

    audioContext = new AudioContext();
    source = audioContext.createMediaStreamSource(stream);
    processor = audioContext.createScriptProcessor(4096, 1, 1);

    processor.onaudioprocess = (event) => {
      if (!socket || socket.readyState !== WebSocket.OPEN) return;

      const input = event.inputBuffer.getChannelData(0);
      const downsampled = downsampleBuffer(input, audioContext.sampleRate, 16000);
      const pcm16 = floatTo16BitPCM(downsampled);
      socket.send(pcm16);
    };

    source.connect(processor);

    const zeroGain = audioContext.createGain();
    zeroGain.gain.value = 0;
    processor.connect(zeroGain);
    zeroGain.connect(audioContext.destination);

    setStatus("Mic streaming. Speak Finnish.");
  } catch (error) {
    console.error(error);
    setStatus("Error: " + error.message);
  }
}

function stop() {
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: "flush" }));
  }

  if (processor) {
    processor.disconnect();
    processor = null;
  }

  if (source) {
    source.disconnect();
    source = null;
  }

  if (audioContext) {
    audioContext.close();
    audioContext = null;
  }

  if (stream) {
    stream.getTracks().forEach(track => track.stop());
    stream = null;
  }

  setStatus("Mic stopped. WebSocket still connected.");
}

window.addEventListener("beforeunload", () => {
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.close();
  }
});
</script>
</body>
</html>
"""


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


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


def translate_fi_to_en(text: str) -> str:
    inputs = translator_tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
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

    en_text = translate_fi_to_en(fi_text)

    return {
        "type": "subtitle",
        "fi": fi_text,
        "en": en_text,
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
    return HTMLResponse(HTML)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("Browser connected.", flush=True)

    audio_buffer = bytearray()
    last_fi_text = ""
    chunk_counter = 0

    async def process_chunk(chunk_bytes: bytes, reason: str):
        nonlocal last_fi_text

        async with inference_lock:
            result = await asyncio.to_thread(transcribe_and_translate, chunk_bytes)

        if result is None:
            return

        if result["fi"] == last_fi_text:
            return

        last_fi_text = result["fi"]
        result["start_time"] = reason

        print(f"\nFI: {result['fi']}", flush=True)
        print(f"EN: {result['en']}", flush=True)
        print(f"RMS: {result['rms']} | reason: {reason}", flush=True)

        await websocket.send_text(json.dumps(result, ensure_ascii=False))

    try:
        while True:
            message = await websocket.receive()

            if message["type"] == "websocket.disconnect":
                break

            if message.get("bytes") is not None:
                audio_buffer.extend(message["bytes"])
                chunk_counter += 1

                if chunk_counter % 100 == 0:
                    audio_float = pcm16_bytes_to_float32(bytes(audio_buffer[-CHUNK_BYTES:]))
                    print(
                        f"Receiving audio... buffer={len(audio_buffer)} bytes, "
                        f"rms={audio_rms(audio_float):.1f}",
                        flush=True,
                    )

                while len(audio_buffer) >= CHUNK_BYTES:
                    chunk = bytes(audio_buffer[:CHUNK_BYTES])
                    del audio_buffer[:STEP_BYTES]
                    asyncio.create_task(process_chunk(chunk, "chunk"))

            elif message.get("text") is not None:
                try:
                    data = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue

                if data.get("type") == "flush":
                    if len(audio_buffer) >= MIN_FLUSH_BYTES:
                        chunk = bytes(audio_buffer)
                        audio_buffer.clear()
                        await process_chunk(chunk, "flush")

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
