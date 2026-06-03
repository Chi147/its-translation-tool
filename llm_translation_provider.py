import os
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

def build_translation_prompt(text, source_language="auto", target_language="auto"):
    return f"""

    You are a real-time translation engine for technical conversations and guest speeches.
    Translate the user's message accurately and naturally.

    Rules:
    - Preserve the technical terms when direct translation would sound unnatural.
    - Use the correct technical meaning, not the everyday meaning, when context suggests a technical topic.
    - Do not add explanations.
    - Do not summarize.
    - Output only the translated sentence.
    - Source language: {source_language}
    - Target language: {target_language}

    Text:
    {text}
    """.strip()

def make_openai_client():
    api_key = get_env("OPEN_API_KEY")

    if not api_key:
        raise LLMTranslationError(
            "OPEN_API_KEY is missing. Add it to .env before using OpenAI."
        )
    
    return OpenAI(api_key=api_key)

def make_qwen_client():
    base_url = get_env("QWEN_BASE_URL")

    if not base_url:
        raise LLMTranslationError(
            "QWEN_BASE_URL is missing. Add to your local Qwen server URL to .env"
        )

    api_key = get_env("QWEN_API_KEY", "EMPTY")

    return OpenAI(
        api_key=api_key,
        base_url=base_url,
    )

def translate_with_llm(
    text,
    provider=None,
    source_language="auto",
    target_language="auto",
    model=None,
):
    provider = provider or get_env("TRANSLATION_PROVIDER", "qwen")

    if provider == "auto":
        #prefer local Qwen, otherwise use OpenAI
        if get_env("QWEN_BASE_URL"):
            provider = "qwen"
        else:
            provider = "openai"

    if provider == "openai":
        client = make_openai_client()
        model = model or get_env("OPENAI_MODEL", "gpt-4.1-mini")

    elif provider == "qwen":
        client = make_qwen_client()
        model = model or get_env("QWEN_MODEL", "qwen")

    else:
        raise LLMTranslationError(
            f"Unknown translation provider: {provider}. Use openai, qwen, or auto."
        )

    prompt = build_translation_prompt (
        text=text,
        source_language=source_language,
        target_language=target_language,
    )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You translate speech text for a live bilingual technical conversation.",
            },
            {
                "role": "user",
                "content": prompt,
            }
        ],
        temperature=0.1,
    )

    return response.choices[0].message.content.strip()