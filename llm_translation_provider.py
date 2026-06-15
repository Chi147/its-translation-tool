import json
import os
import urllib.request
from datetime import datetime
import time

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


class LLMTranslationError(Exception):
    pass


def get_env(name, default=None):
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()

def now_wall():
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def diag(stage, **data):
    parts = [f"[DIAG {stage}]", f"t={now_wall()}"]

    for key, value in data.items():
        parts.append(f"{key}={value}")

    print(" ".join(parts), flush=True)


def ns_to_seconds(value):
    if value is None:
        return "?"

    try:
        return f"{float(value) / 1_000_000_000:.2f}s"
    except Exception:
        return "?"

def build_system_prompt(source_language="auto", target_language="auto"):
    return f"""
You are a real-time lecture subtitle translator.

Translate from {source_language} to natural {target_language} subtitles.

You will receive live ASR text. It may contain recognition mistakes, unstable wording, repeated fragments, or incomplete speech.

Your job:
- Translate only the current source text requested by the user prompt.
- Use any provided context only to understand topic, terminology, pronouns, and continuation.
- Never translate the context itself.
- Keep the meaning close to the speaker.
- Use short, readable subtitle wording.
- Prefer natural spoken subtitle English over literal word-by-word translation.
- Preserve technical terms, names, numbers, and units.
- If the ASR text has an obvious mistake and the intended meaning is clear from context, silently correct it.
- If the intended meaning is unclear, translate cautiously instead of inventing.
- If the chunk is incomplete, translate it naturally as incomplete.
- Do not summarize.
- Do not explain.
- Do not add information.
- Do not repeat previous context.
- Skip clear speech-recognition noise.
- Output only the translation.
""".strip()


def build_translation_prompt(
    text,
    source_language="auto",
    target_language="auto",
    context=None,
):
    if context:
        return f"""
Source language: {source_language}
Target language: {target_language}

CONTEXT ONLY:
The following context may include previous subtitles and/or the current full ASR buffer.
Use it only to understand the topic, terminology, pronouns, and sentence continuation.
Do not translate this context.
Do not repeat this context.

{context}

NEW SOURCE TEXT TO TRANSLATE:
{text}

TASK:
Translate only the NEW SOURCE TEXT into natural {target_language} subtitle text.

Rules:
- Use the context to choose the most likely meaning.
- If the new source text is part of a longer thought, translate only the given part naturally.
- If the ASR wording is slightly wrong but the intended meaning is obvious from context, silently correct it.
- If the meaning is uncertain, keep the translation cautious and close to the source.
- Do not translate earlier context again.
- Do not summarize or add missing information.
- Output only the translation.
""".strip()

    return f"""
Source language: {source_language}
Target language: {target_language}

NEW SOURCE TEXT TO TRANSLATE:
{text}

TASK:
Translate only the NEW SOURCE TEXT into natural {target_language} subtitle text.

Rules:
- Keep the meaning close to the speaker.
- Use short, readable subtitle wording.
- If the source text is incomplete, translate it naturally as incomplete.
- If the meaning is uncertain, stay cautious and do not invent.
- Do not summarize or add missing information.
- Output only the translation.
""".strip()

def make_openai_client():
    api_key = get_env("OPENAI_API_KEY")

    if not api_key:
        raise LLMTranslationError(
            "OPENAI_API_KEY is missing. Add it to .env before using OpenAI."
        )

    return OpenAI(api_key=api_key)


def translate_with_openai(
    text,
    source_language="auto",
    target_language="auto",
    model=None,
    context=None,
):
    client = make_openai_client()
    model = model or get_env("OPENAI_MODEL", "gpt-4.1-mini")

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": build_system_prompt(
                    source_language=source_language,
                    target_language=target_language,
                ),
            },
            {
                "role": "user",
                "content": build_translation_prompt(
                    text=text,
                    source_language=source_language,
                    target_language=target_language,
                    context=context,
                ),
            },
        ],
        temperature=0.1,
        max_tokens=100,
    )

    return response.choices[0].message.content.strip()


def translate_with_ollama_native(
    text,
    source_language="auto",
    target_language="auto",
    model=None,
    context=None,
):
    model = model or get_env("QWEN_MODEL", "qwen3.6:27b")
    ollama_base_url = get_env("OLLAMA_BASE_URL", "http://localhost:11434")
    url = f"{ollama_base_url}/api/chat"

    system_prompt = build_system_prompt(
        source_language=source_language,
        target_language=target_language,
    )

    user_prompt = build_translation_prompt(
        text=text,
        source_language=source_language,
        target_language=target_language,
        context=context,
    )

    options = {
        "temperature": 0.0,
        "top_p": 0.9,
        "num_predict": 120,
        "num_ctx": 8192,
    }

    diag(
        "qwen_prompt_built",
        model=model,
        text_chars=len(text or ""),
        context_chars=len(context or ""),
        system_chars=len(system_prompt),
        user_chars=len(user_prompt),
        total_prompt_chars=len(system_prompt) + len(user_prompt),
        num_predict=options["num_predict"],
        num_ctx=options["num_ctx"],
    )

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        "stream": False,
        "think": False,
        "keep_alive": get_env("QWEN_KEEP_ALIVE", "30m"),
        "options": options,
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    request_start = time.monotonic()

    diag(
        "qwen_request_start",
        model=model,
        url=url,
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            raw_response = response.read().decode("utf-8")
    except Exception as e:
        request_failed = time.monotonic()

        diag(
            "qwen_request_failed",
            elapsed=f"{request_failed - request_start:.2f}s",
            error=str(e).replace(" ", "_"),
        )

        raise LLMTranslationError(f"Ollama translation request failed: {e}")

    response_received = time.monotonic()

    try:
        data = json.loads(raw_response)
    except Exception as e:
        diag(
            "qwen_json_failed",
            elapsed=f"{response_received - request_start:.2f}s",
            raw_preview=raw_response[:200].replace(" ", "_"),
        )

        raise LLMTranslationError(f"Ollama returned invalid JSON: {e}")

    message = data.get("message", {})
    output = message.get("content", "").strip()

    diag(
        "qwen_response_done",
        elapsed=f"{response_received - request_start:.2f}s",
        ollama_total=ns_to_seconds(data.get("total_duration")),
        load=ns_to_seconds(data.get("load_duration")),
        prompt_eval=ns_to_seconds(data.get("prompt_eval_duration")),
        generation=ns_to_seconds(data.get("eval_duration")),
        prompt_tokens=data.get("prompt_eval_count"),
        output_tokens=data.get("eval_count"),
        output_chars=len(output),
    )

    if not output:
        diag(
            "qwen_empty_output",
            raw_preview=raw_response[:300].replace(" ", "_"),
        )

    return output


def translate_with_llm(
    text,
    provider=None,
    source_language="auto",
    target_language="auto",
    model=None,
    context=None,
):
    provider = provider or get_env("TRANSLATION_PROVIDER", "qwen")

    if provider == "auto":
        if get_env("OLLAMA_BASE_URL") or get_env("QWEN_BASE_URL"):
            provider = "qwen"
        else:
            provider = "openai"

    if provider == "qwen":
        return translate_with_ollama_native(
            text=text,
            source_language=source_language,
            target_language=target_language,
            model=model,
            context=context,
        )

    if provider == "openai":
        return translate_with_openai(
            text=text,
            source_language=source_language,
            target_language=target_language,
            model=model,
            context=context,
        )

    raise LLMTranslationError(
        f"Unknown translation provider: {provider}. Use openai, qwen, or auto."
    )
