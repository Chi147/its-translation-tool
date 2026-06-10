import json
import os
import urllib.request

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


def build_system_prompt(source_language="auto", target_language="auto"):
    return f"""
You are a real-time subtitle translator.

Translate from {source_language} to {target_language}.
Use natural {target_language} subtitle wording.
Keep the translation as close as possible to the speaker's original wording while remaining understandable.
Do not summarize, explain, or add information.
Skip clear speech-recognition noise.
If speech is unclear but possibly meaningful, write [inaudible].
Output only the translation.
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

Previous finalized subtitles for context only.
Do not translate this context again.

{context}

Current speech to translate:
{text}

Translate only the current speech.
Output only the translation.
""".strip()

    return f"""
Source language: {source_language}
Target language: {target_language}

Current speech to translate:
{text}

Translate only the current speech.
Output only the translation.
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

    payload = {
        "model": model,
        "messages": [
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
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 100,
            "num_ctx": 8192,
        },
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))
    except Exception as e:
        raise LLMTranslationError(f"Ollama translation request failed: {e}")

    return data.get("message", {}).get("content", "").strip()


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
