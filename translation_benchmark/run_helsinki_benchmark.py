import json
import time
import uuid
from pathlib import Path
from datetime import datetime

import pandas as pd
from transformers import MarianMTModel, MarianTokenizer


DATA_PATH = Path("translation_benchmark/data/test_set.jsonl")
OUTPUT_DIR = Path("translation_benchmark/outputs")
RESULTS_DIR = Path("translation_benchmark/results")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


HELSINKI_MODELS = {
    "fi-en": "Helsinki-NLP/opus-mt-fi-en",
    "en-fi": "Helsinki-NLP/opus-mt-en-fi",
}


loaded_models = {}


def load_test_set(path):
    samples = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))

    return samples


def get_helsinki_model(direction):
    model_name = HELSINKI_MODELS[direction]

    if model_name not in loaded_models:
        print(f"Loading {model_name}")
        tokenizer = MarianTokenizer.from_pretrained(model_name)
        model = MarianMTModel.from_pretrained(model_name)
        loaded_models[model_name] = tokenizer, model

    return model_name, loaded_models[model_name]


def translate_helsinki(text, direction):
    model_name, (tokenizer, model) = get_helsinki_model(direction)

    start = time.perf_counter()

    encoded = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    )

    generated = model.generate(**encoded, max_length=512)
    output = tokenizer.decode(generated[0], skip_special_tokens=True)

    end = time.perf_counter()

    latency_ms = round((end - start) * 1000, 2)

    return model_name, output, latency_ms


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


def run_benchmark():
    run_id = str(uuid.uuid4())[:8]
    timestamp = datetime.now().isoformat(timespec="seconds")

    samples = load_test_set(DATA_PATH)
    rows = []

    print(f"Loaded {len(samples)} samples")
    print(f"Run ID: {run_id}")

    for sample in samples:
        direction = sample["direction"]

        row = {
            "run_id": run_id,
            "timestamp": timestamp,
            "sample_id": sample["id"],
            "direction": direction,
            "provider": "helsinki-nlp",
            "model": "",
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
            model_name, output, latency_ms = translate_helsinki(
                text=sample["source"],
                direction=direction,
            )

            issues = detect_output_issues(output)

            row.update(
                {
                    "model": model_name,
                    "output": output,
                    "latency_ms": latency_ms,
                    "success": True,
                    "output_chars": len(output),
                    **issues,
                }
            )

            print(f"  {sample['id']} | {direction} | {latency_ms} ms | OK")

        except Exception as e:
            row["error"] = str(e)
            print(f"  {sample['id']} | {direction} | FAILED | {e}")

        rows.append(row)

    output_path = OUTPUT_DIR / f"helsinki_outputs_{run_id}.jsonl"
    csv_path = RESULTS_DIR / f"helsinki_outputs_{run_id}.csv"
    summary_path = RESULTS_DIR / f"helsinki_summary_{run_id}.csv"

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