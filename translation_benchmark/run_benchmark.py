import json
import time
import uuid
from pathlib import Path
from datetime import datetime

import pandas as pd

# Import your existing LLM function
from llm_translation_provider import translate_with_llm


DATA_PATH = Path("translation_benchmark/data/test_set.jsonl")
OUTPUT_DIR = Path("translation_benchmark/outputs")
RESULTS_DIR = Path("translation_benchmark/results")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


MODELS_TO_TEST = [
    {
        "provider": "qwen",
        "model": "qwen3:8b",
        "name": "qwen3_8b",
    },
    {
        "provider": "openai",
        "model": "gpt-4.1-mini",
        "name": "openai_gpt_4_1_mini",
    },
]


def load_test_set(path):
    samples = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))

    return samples


def get_languages(direction):
    if direction == "fi-en":
        return "Finnish", "English"
    elif direction == "en-fi":
        return "English", "Finnish"
    else:
        return "auto", "auto"


def detect_output_issues(output):
    output_lower = output.lower()

    return {
        "empty_output": len(output.strip()) == 0,
        "contains_thinking_tag": "<think>" in output_lower or "</think>" in output_lower,
        "contains_explanation": any(
            phrase in output_lower
            for phrase in [
                "here is the translation",
                "the translation is",
                "this means",
                "explanation",
            ]
        ),
    }


def run_llm_model(sample, provider, model):
    source_language, target_language = get_languages(sample["direction"])

    start = time.perf_counter()

    output = translate_with_llm(
        text=sample["source"],
        provider=provider,
        source_language=source_language,
        target_language=target_language,
        model=model,
    )

    end = time.perf_counter()

    latency_ms = round((end - start) * 1000, 2)

    return output, latency_ms


def run_benchmark():
    run_id = str(uuid.uuid4())[:8]
    timestamp = datetime.now().isoformat(timespec="seconds")

    samples = load_test_set(DATA_PATH)
    rows = []

    print(f"Loaded {len(samples)} samples")
    print(f"Run ID: {run_id}")

    for model_config in MODELS_TO_TEST:
        provider = model_config["provider"]
        model = model_config["model"]
        model_name = model_config["name"]

        print(f"\nTesting {provider} / {model}")

        for sample in samples:
            row = {
                "run_id": run_id,
                "timestamp": timestamp,
                "sample_id": sample["id"],
                "direction": sample["direction"],
                "provider": provider,
                "model": model,
                "source": sample["source"],
                "reference": sample.get("reference", ""),
                "output": "",
                "latency_ms": None,
                "success": False,
                "error": "",
                "input_chars": len(sample["source"]),
                "output_chars": 0,
                "empty_output": None,
                "contains_thinking_tag": None,
                "contains_explanation": None,
            }

            try:
                output, latency_ms = run_llm_model(
                    sample=sample,
                    provider=provider,
                    model=model,
                )

                issues = detect_output_issues(output)

                row.update(
                    {
                        "output": output,
                        "latency_ms": latency_ms,
                        "success": True,
                        "output_chars": len(output),
                        **issues,
                    }
                )

                print(
                    f"  {sample['id']} | {sample['direction']} | "
                    f"{latency_ms} ms | OK"
                )

            except Exception as e:
                row["error"] = str(e)
                print(
                    f"  {sample['id']} | {sample['direction']} | FAILED | {e}"
                )

            rows.append(row)

    output_path = OUTPUT_DIR / f"benchmark_outputs_{run_id}.jsonl"
    csv_path = RESULTS_DIR / f"benchmark_outputs_{run_id}.csv"
    summary_path = RESULTS_DIR / f"summary_{run_id}.csv"

    with open(output_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

    summary = (
        df.groupby(["provider", "model", "direction"])
        .agg(
            samples=("sample_id", "count"),
            success_rate=("success", "mean"),
            avg_latency_ms=("latency_ms", "mean"),
            median_latency_ms=("latency_ms", "median"),
            p95_latency_ms=("latency_ms", lambda x: x.dropna().quantile(0.95)),
            empty_outputs=("empty_output", "sum"),
            thinking_tag_outputs=("contains_thinking_tag", "sum"),
            explanation_outputs=("contains_explanation", "sum"),
        )
        .reset_index()
    )

    summary["success_rate"] = (summary["success_rate"] * 100).round(2)
    summary["avg_latency_ms"] = summary["avg_latency_ms"].round(2)
    summary["median_latency_ms"] = summary["median_latency_ms"].round(2)
    summary["p95_latency_ms"] = summary["p95_latency_ms"].round(2)

    summary.to_csv(summary_path, index=False)

    print("\nSaved:")
    print(f"- {output_path}")
    print(f"- {csv_path}")
    print(f"- {summary_path}")


if __name__ == "__main__":
    run_benchmark()