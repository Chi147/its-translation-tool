import json
import os
import time
from pathlib import Path

import requests


API_URL = "http://ailab3.samk.fi:2084/v1/chat/completions"
MODEL = "/home/user/shared_read_only/LLM/models/Qwen3.5-397B-A17B-NVFP4"

API_KEY = os.environ.get("AILAB_API_KEY")

if not API_KEY:
    raise RuntimeError("Missing AILAB_API_KEY. Run: export AILAB_API_KEY='your_key_here'")


HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}


SYSTEM_PROMPT = """
You are a Finnish-to-English live subtitle editor and translator.

Your task:
1. Clean the Finnish ASR transcript lightly.
2. Fix obvious speech-to-text or chunk-boundary errors only when the intended meaning is clear.
3. Preserve names, places, organizations, acronyms, and technical terms.
4. Translate the cleaned Finnish into natural English subtitles.
5. Do not add new information.
6. If uncertain, keep the original meaning and avoid guessing too much.
7. Return only valid JSON.

JSON format:
{
  "clean_fi": "...",
  "en": "..."
}
"""


def call_llm(raw_fi: str, context: str = ""):
    user_prompt = f"""
Context:
{context}

Raw Finnish ASR transcript:
{raw_fi}

Return cleaned Finnish and English translation as JSON.
"""

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT.strip()},
            {"role": "user", "content": user_prompt.strip()},
        ],
        "temperature": 0.1,
        "max_tokens": 500,
    }

    response = requests.post(
        API_URL,
        headers=HEADERS,
        json=payload,
        timeout=120,
    )

    response.raise_for_status()
    data = response.json()

    content = data["choices"][0]["message"]["content"].strip()

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {
            "clean_fi": raw_fi,
            "en": f"JSON_PARSE_ERROR: {content}",
        }


def main():
    input_path = Path("results/fi_eval_segments.txt")
    output_path = Path("results/local_llm_translation_test.md")

    lines = input_path.read_text(encoding="utf-8").splitlines()
    segments = [line.strip() for line in lines if line.strip()]

    context = (
        "This is a university subtitle translation test. "
        "The topic may include artificial intelligence, technology, education, "
        "culture, job interviews, or general guest speaker content."
    )

    out = []
    out.append("# Local LLM Translation Test\n")
    out.append(f"Model: `{MODEL}`\n")

    for i, fi in enumerate(segments, start=1):
        print(f"{i}/{len(segments)} Translating...")

        start = time.time()
        result = call_llm(fi, context=context)
        elapsed = time.time() - start

        clean_fi = result.get("clean_fi", fi)
        en = result.get("en", "")

        print("FI:", clean_fi)
        print("EN:", en)
        print(f"Time: {elapsed:.2f}s\n")

        out.append(f"## {i}\n")
        out.append(f"**Raw FI:** {fi}\n\n")
        out.append(f"**Clean FI:** {clean_fi}\n\n")
        out.append(f"**EN:** {en}\n\n")
        out.append(f"`time: {elapsed:.2f}s`\n")

    output_path.write_text("\n".join(out), encoding="utf-8")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
