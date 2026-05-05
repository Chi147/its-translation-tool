import argparse
from pathlib import Path

import librosa
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor


def transcribe_chunk(audio_chunk, processor, model, device):
    inputs = processor(
        audio_chunk,
        sampling_rate=16000,
        return_tensors="pt",
        padding=True,
    )

    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        logits = model(input_values).logits

    predicted_ids = torch.argmax(logits, dim=-1)
    text = processor.batch_decode(predicted_ids)[0]

    return text.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio_path")
    parser.add_argument(
        "--model",
        default="jonatasgrosman/wav2vec2-large-xlsr-53-finnish",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=int,
        default=15,
    )

    args = parser.parse_args()

    audio_path = Path(args.audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(audio_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Audio: {audio_path}")
    print(f"Model: {args.model}")
    print(f"Device: {device}")
    print("Loading model...")

    processor = Wav2Vec2Processor.from_pretrained(args.model)
    model = Wav2Vec2ForCTC.from_pretrained(args.model).to(device)
    model.eval()

    print("Loading audio...")
    audio, sample_rate = librosa.load(str(audio_path), sr=16000, mono=True)

    chunk_size = args.chunk_seconds * 16000
    total_samples = len(audio)

    print("\n--- Transcription ---\n")

    for start in range(0, total_samples, chunk_size):
        end = min(start + chunk_size, total_samples)
        chunk = audio[start:end]

        if len(chunk) < 16000:
            continue

        start_sec = start / 16000
        end_sec = end / 16000

        text = transcribe_chunk(chunk, processor, model, device)

        if text:
            print(f"[{start_sec:.1f}s - {end_sec:.1f}s]")
            print(text)
            print()


if __name__ == "__main__":
    main()
