# Test notes

Run: 20260706_074438_streaming_fw_browser_realtime_append_test

## What changed

* Kept bigger Qwen chunks.
* Kept `QWEN_LOOKAHEAD_WORDS = 0`.
* Fixed/confirmed timing behavior after previous backlog issue.

## Audio/source

* 5-minute Finnish podcast/interview audio about digital resilience.

## Result

* Latency: successful. First subtitle had some startup delay, but after that timing felt close to realtime. Most translations appeared with only a small delay.
* Translation quality: generally good and much more natural than tiny-chunk tests.
* Dropped chunks: no obvious major dropped chunks noticed.
* Repetition: much lower than earlier lookahead version.
* Problems noticed: some awkward joins still happen when one English line continues into the next. ASR name/word errors still affect translation.

## Decision

* Keep / modify: Keep this direction.
* This is the best realtime result so far.
* Next work should focus on polishing English joining and ASR error handling, not latency.
