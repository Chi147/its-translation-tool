import sys
import torch
from faster_whisper import WhisperModel
from transformers import MarianMTModel, MarianTokenizer

audio_path = sys.argv[1]

device = "cuda" if torch.cuda.is_available() else "cpu"

stt = WhisperModel("large-v3", device = device, compute_type="float16")

segments, info = stt.transcribe(audio_path, beam_size=5,language = "fi", vad_filter=True)

direction = "fi-en" if info.language == "fi" else "en-fi"

model_name = "Helsinki-NLP/opus-mt-fi-en" if direction == "fi-en" else "Helsinki-NLP/opus-mt-en-fi"

tokenizer = MarianTokenizer.from_pretrained(model_name)
translator = MarianMTModel.from_pretrained(model_name).to(device)

print("Detected language: ", info.language)
print("Translation direction: ", direction)
print()

for segment in segments:
    text = segment.text.strip()
    if not text:
        continue

    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    output = translator.generate(**inputs)
    translated = tokenizer.decode(output[0], skip_special_tokens=True)

    print(f"[{segment.start:.1f}s - {segment.end:.1f}s]")

    print("Original: ", text)
    print("Translated: ", translated)
    print()