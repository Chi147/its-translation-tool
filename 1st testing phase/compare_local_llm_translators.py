import argparse
import gc
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


MODELS = {
    "tower": {
        "hf_name": "Unbabel/TowerInstruct-7B-v0.2",
        "type": "chat",
    },
    "tower_mistral": {
        "hf_name": "Unbabel/TowerInstruct-Mistral-7B-v0.2",
        "type": "chat",
    },
    "qwen25": {
        "hf_name": "Qwen/Qwen2.5-7B-Instruct",
        "type": "chat",
    },
    "qwen3": {
        "hf_name": "Qwen/Qwen3-8B",
        "type": "chat",
    },
    "alma": {
        "hf_name": "haoranxu/ALMA-7B-R",
        "type": "alma",
    },
}


SYSTEM_PROMPT = """
You are a Finnish-to-English subtitle translator.

Translate the Finnish text into natural English.
Preserve names, places, organizations, acronyms, and technical terms.
Do not add new information.
If the Finnish text is informal spoken language, translate the meaning naturally.
Return only the English translation, no explanations.
""".strip()


def read_segments(path: str):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def load_model(model_key: str):
    spec = MODELS[model_key]
    model_name = spec["hf_name"]

    print(f"\nLoading {model_key}: {model_name}")
    print("Device:", DEVICE)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="left",
    )

    if DEVICE == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
        )

    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer, model, spec


def clean_model_output(text: str) -> str:
    text = text.strip()

    # Remove common prompt echoes if the model repeats them.
    text = re.sub(r"^English:\s*", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^Translation:\s*", "", text, flags=re.IGNORECASE).strip()

    # Qwen3 may output thinking tags depending on config/model.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    return text


def make_chat_prompt(text: str):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Translate this Finnish subtitle into natural English.\n\n"
                f"Finnish: {text}\n"
                "English:"
            ),
        },
    ]


def make_alma_prompt(text: str):
    return f"Translate this from Finnish to English:\nFinnish: {text}\nEnglish:"


def generate_chat(text: str, tokenizer, model):
    messages = make_chat_prompt(text)

    try:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        # Fallback if the model/tokenizer has no chat template.
        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Finnish: {text}\n"
            "English:"
        )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    ).to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            temperature=None,
            top_p=None,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output[0][inputs["input_ids"].shape[-1]:]
    decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return clean_model_output(decoded)


def generate_alma(text: str, tokenizer, model):
    prompt = make_alma_prompt(text)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output[0][inputs["input_ids"].shape[-1]:]
    decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return clean_model_output(decoded)


def translate(text: str, tokenizer, model, spec):
    if spec["type"] == "alma":
        return generate_alma(text, tokenizer, model)

    return generate_chat(text, tokenizer, model)


def unload_model(tokenizer, model):
    del tokenizer
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/fi_eval_segments.txt")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["tower", "qwen25", "alma"],
        choices=list(MODELS.keys()),
    )
    parser.add_argument("--output", default="results/local_llm_translation_comparison.md")
    args = parser.parse_args()

    segments = read_segments(args.input)

    out = []
    out.append("# Local LLM Translation Comparison\n")
    out.append(f"Input file: `{args.input}`\n")
    out.append(f"Device: `{DEVICE}`\n")

    for model_key in args.models:
        tokenizer, model, spec = load_model(model_key)

        out.append(f"\n## {model_key}\n")
        out.append(f"Model: `{spec['hf_name']}`\n")

        for i, fi in enumerate(segments, start=1):
            print(f"[{model_key}] {i}/{len(segments)}")

            start = time.time()

            try:
                en = translate(fi, tokenizer, model, spec)
            except Exception as e:
                en = f"ERROR: {repr(e)}"

            elapsed = time.time() - start

            print("FI:", fi)
            print("EN:", en)
            print(f"Time: {elapsed:.2f}s\n")

            out.append(f"### {i}\n")
            out.append(f"**FI:** {fi}\n\n")
            out.append(f"**EN:** {en}\n\n")
            out.append(f"`time: {elapsed:.2f}s`\n")

        unload_model(tokenizer, model)

    Path(args.output).write_text("\n".join(out), encoding="utf-8")
    print(f"\nSaved comparison to: {args.output}")


if __name__ == "__main__":
    main()
