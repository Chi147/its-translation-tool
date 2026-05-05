import re
import threading

import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from RealtimeSTT import AudioToTextRecorder
from transformers import MarianMTModel, MarianTokenizer
import audioop


app = FastAPI()

recorder = None
translator_tokenizer = None
translator_model = None

device = "cuda" if torch.cuda.is_available() else "cpu"
last_fi_text = ""


HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Laptop Mic → GPU Server</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 40px; }
    button { font-size: 18px; padding: 10px 16px; margin-right: 8px; }
    #status { margin-top: 20px; font-weight: bold; }
  </style>
</head>
<body>
  <h1>Laptop Mic → GPU Server</h1>
  <button onclick="start()">Start mic</button>
  <button onclick="stop()">Stop</button>
  <div id="status">Not started</div>

<script>
let audioContext = null;
let source = null;
let processor = null;
let socket = null;
let stream = null;
let silenceTimer = null;

function setStatus(message) {
  document.getElementById("status").textContent = message;
  console.log(message);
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

function sendSilenceChunk() {
  if (!socket || socket.readyState !== WebSocket.OPEN) return;

  // 100 ms silence at 16 kHz, 16-bit PCM
  const samples = 1600;
  const silence = new ArrayBuffer(samples * 2);
  socket.send(silence);
}

function startSilencePump() {
  stopSilencePump();
  silenceTimer = setInterval(sendSilenceChunk, 100);
}

function stopSilencePump() {
  if (silenceTimer) {
    clearInterval(silenceTimer);
    silenceTimer = null;
  }
}

async function start() {
  try {
    stopSilencePump();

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

    // Keep processor alive but prevent echo/feedback.
    const zeroGain = audioContext.createGain();
    zeroGain.gain.value = 0;
    processor.connect(zeroGain);
    zeroGain.connect(audioContext.destination);

    setStatus("Mic streaming. Speak Finnish. Watch server terminal.");
  } catch (error) {
    console.error(error);
    setStatus("Error: " + error.message);
  }
}

function stop() {
  // Important: do not close the WebSocket.
  // Keep sending silence so RealtimeSTT can finish/reset cleanly.
  startSilencePump();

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

  setStatus("Mic stopped. Sending silence to keep recorder stable.");
}
</script>
</body>
</html>
"""


def translate_fi_to_en(text):
    global translator_tokenizer, translator_model, device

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


def is_bad_transcript(text):
    text = text.strip()

    if not text:
        return True

    # Ignore outputs mostly made of dots, hyphens, spaces, etc.
    symbol_count = sum(1 for c in text if c in ".…- ")
    if symbol_count / max(len(text), 1) > 0.6:
        return True

    # Catch repeated-character hallucinations:
    # He-e-e-e-r-r-r-r or M-m-m-m-m
    compressed = re.sub(r"[-\\s]+", "", text.lower())
    if re.search(r"([a-zåäö])\\1{8,}", compressed):
        return True

    # Catch repeated short syllables:
    # Lu-lu-lu-lu-lu-lu
    parts = re.findall(r"[a-zåäö]{1,3}", text.lower())
    if "-" in text and len(parts) >= 10:
        most_common_count = max(parts.count(p) for p in set(parts))
        if most_common_count / len(parts) > 0.5:
            return True

    # Ignore one very long nonsense word.
    words = text.split()
    if len(words) == 1 and len(text) > 40:
        return True

    return False


def print_live_text(text):
    text = text.strip()

    if text and not is_bad_transcript(text):
        print(f"\rLIVE FI: {text[-120:]}", end="", flush=True)


def print_final_text(text):
    global last_fi_text

    text = text.strip()

    if is_bad_transcript(text):
        print(f"\nSKIPPED BAD FI: {text}", flush=True)
        return

    if text == last_fi_text:
        print(f"\nSKIPPED DUPLICATE: {text}", flush=True)
        return

    last_fi_text = text

    translated = translate_fi_to_en(text)

    print(f"\nFI: {text}", flush=True)
    print(f"EN: {translated}", flush=True)


def on_recording_start():
    print("\n[Recording started]", flush=True)


def on_recording_stop():
    print("\n[Recording stopped]", flush=True)


def transcription_loop():
    while True:
        recorder.text(print_final_text)


@app.on_event("startup")
def startup():
    global recorder, translator_model, translator_tokenizer

    print("Loading RealtimeSTT recorder...", flush=True)

    recorder = AudioToTextRecorder(
        use_microphone=False,
        model="large-v3",
        language="fi",
        device="cuda",
        compute_type="float16",
        spinner=False,

        silero_use_onnx=True,
        silero_deactivity_detection=True,
        silero_sensitivity=0.7,
        webrtc_sensitivity=1,

        post_speech_silence_duration=0.5,
        min_length_of_recording=1.0,
        min_gap_between_recordings=0.4,
        pre_recording_buffer_duration=0.3,

        enable_realtime_transcription=True,
        realtime_model_type="small",
        on_realtime_transcription_update=print_live_text,
        realtime_processing_pause=0.15,

        on_recording_start=on_recording_start,
        on_recording_stop=on_recording_stop,

        beam_size=5,
    )

    print("Loading Finnish -> English translation model...", flush=True)

    translator_model_name = "Helsinki-NLP/opus-mt-fi-en"

    translator_tokenizer = MarianTokenizer.from_pretrained(translator_model_name)
    translator_model = MarianMTModel.from_pretrained(translator_model_name)

    if device == "cuda":
        translator_model = translator_model.to("cuda")

    translator_model.eval()

    thread = threading.Thread(target=transcription_loop, daemon=True)
    thread.start()

    print("Recorder and translator ready.", flush=True)


@app.get("/")
def index():
    return HTMLResponse(HTML)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("Browser connected.", flush=True)

    try:
        chunk_count = 0

        while True:
            audio_chunk = await websocket.receive_bytes()
            recorder.feed_audio(audio_chunk)

            chunk_count += 1

            if chunk_count % 100 == 0:
                try:
                    rms = audioop.rms(audio_chunk, 2)  # 2 bytes = 16-bit PCM
                except Exception:
                    rms = -1

                print(f"Receiving audio chunks... audio level={rms}", flush=True)

    except WebSocketDisconnect:
        print("Browser disconnected.", flush=True)


if __name__ == "__main__":
    uvicorn.run(
        "browser_mic_server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
    )