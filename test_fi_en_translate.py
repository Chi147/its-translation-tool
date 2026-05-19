import sys
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else "Helsinki-NLP/opus-mt-tc-big-fi-en"

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading model: {MODEL_NAME}")
print(f"Device: {device}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)

def translate_opus(text: str) -> str:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=160,
            num_beams=4,
            do_sample=False,
        )

    return tokenizer.decode(output[0], skip_special_tokens=True)

print("\nPaste Finnish transcript lines. Press Ctrl+D when done.\n")

for line in sys.stdin:
    text = line.strip()

    if not text:
        continue

    # Optional: remove your log prefix if pasted directly from logs
    if "Sentence:" in text:
        text = text.split("Sentence:", 1)[1].strip()

    result = translate_opus(text)

    print("\nFI:", text)
    print("EN:", result)
