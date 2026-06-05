import re
from pathlib import Path

log_path = Path("test_data/video_tests/video_001/logs/live_capture.log")
out_path = Path("test_data/video_tests/video_001/reference/source_segments.txt")

text = log_path.read_text(encoding="utf-8", errors="ignore")

sentences = re.findall(r"\[\d\d:\d\d:\d\d\.\d+\]\s+Sentence:\s*(.+)", text)

out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text("\n".join(sentences) + "\n", encoding="utf-8")

print(f"Extracted {len(sentences)} sentence(s)")
print(f"Saved to {out_path}")

