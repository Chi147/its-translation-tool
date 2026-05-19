import argparse
import gc
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


MODELS = {
    "helsinki_big": {
        "hf_name": "Helsinki-NLP/opus-mt-tc-big-fi-en",
        "type": "generic_seq2seq",
    },
    "nllb_600m": {
        "hf_name": "facebook/nllb-200-distilled-600M",
        "type": "nllb",
    },
    "nllb_13b": {
        "hf_name": "facebook/nllb-200-distilled-1.3B",
        "type": "nllb",
    },
    "madlad_3b": {
        "hf_name": "google/madlad400-3b-mt",
        "type": "madlad",
    },
}


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def read_segments(path: str):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def load_model(model_key: str):
    spec = MODELS[model_key]
    name = spec["hf_name"]

    print(f"\nLoading {model_key}: {name}")
    print(f"Device: {DEVICE}")

    tokenizer = AutoTokenizer.from_pretrained(name)

    if DEVICE == "cuda":
        model = AutoModelForSeq2SeqLM.from_pretrained(
            name,
            torch_dtype=torch.float16,
            device_map="auto",
        )
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(name)

    model.eval()
    return tokenizer, model, spec


def translate_text(text: str, tokenizer, model, spec):
    model_type = spec["type"]

    forced_bos_token_id = None

    if model_type == "nllb":
        tokenizer.src_lang = "fin_Latn"
        forced_bos_token_id = tokenizer.convert_tokens_to_ids("eng_Latn")
        input_text = text

    elif model_type == "madlad":
        # MADLAD uses target-language prefix. <2en> means translate to English.
        input_text = f"<2en> {text}"

    else:
        input_text = text

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )

    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        output = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            max_new_tokens=120,
            num_beams=4,
            early_stopping=True,
        )

    return tokenizer.decode(output[0], skip_special_tokens=True)


def unload_model(model, tokenizer):
    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/fi_eval_segments.txt")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["helsinki_big", "nllb_600m"],
        choices=list(MODELS.keys()),
    )
    parser.add_argument("--output", default="results/free_translation_comparison.md")
    args = parser.parse_args()

    segments = read_segments(args.input)

    out = []
    out.append("# Free Translation Model Comparison\n")
    out.append(f"Input file: `{args.input}`\n")
    out.append(f"Device: `{DEVICE}`\n")

    for model_key in args.models:
        tokenizer, model, spec = load_model(model_key)

        out.append(f"\n## {model_key}\n")
        out.append(f"Model: `{spec['hf_name']}`\n")

        for i, text in enumerate(segments, start=1):
            print(f"[{model_key}] {i}/{len(segments)}")

            start = time.time()
            try:
                translated = translate_text(text, tokenizer, model, spec)
            except Exception as e:
                translated = f"ERROR: {e}"
            elapsed = time.time() - start

            out.append(f"### {i}\n")
            out.append(f"**FI:** {text}\n\n")
            out.append(f"**EN:** {translated}\n\n")
            out.append(f"`time: {elapsed:.2f}s`\n")

        unload_model(model, tokenizer)

    Path(args.output).write_text("\n".join(out), encoding="utf-8")
    print(f"\nSaved comparison to: {args.output}")


if __name__ == "__main__":
    main()
