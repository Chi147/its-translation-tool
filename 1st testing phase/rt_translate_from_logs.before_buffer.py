import re
import sys
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "Helsinki-NLP/opus-mt-tc-big-fi-en"

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"[translator] Loading {MODEL_NAME} on {device}", flush=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
model.eval()

sentence_re = re.compile(r"Sentence:\s*(.+)$")

def translate(text: str) -> str:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=120,
            num_beams=4,
            do_sample=False,
        )

    return tokenizer.decode(output[0], skip_special_tokens=True)

print("[translator] Ready. Waiting for Sentence lines...\n", flush=True)

for line in sys.stdin:
    line = line.strip()

    # Still show original logs if useful
    print(line, flush=True)

    match = sentence_re.search(line)
    if not match:
        continue

    fi_text = match.group(1).strip()

    if not fi_text:
        continue

    try:
        en_text = translate(fi_text)
        print(f"EN Sentence: {en_text}\n", flush=True)
    except Exception as e:
        print(f"[translator error] {e}", flush=True)
