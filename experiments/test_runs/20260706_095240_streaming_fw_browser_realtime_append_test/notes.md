# Test notes

Run: 20260706_095240_streaming_fw_browser_realtime_append_test

## What changed

* Added/passed stronger previous/session context for disambiguation.
* Kept bigger Qwen chunks.
* Kept `QWEN_LOOKAHEAD_WORDS = 0`.

## Audio/source

* Finnish lecture audio about camera technologies, image sensors, matrix sensors, line sensors, and machine vision cameras.

## Result

* Latency: acceptable after startup. First subtitle delay was high, but later chunks stayed close to realtime.
* Translation quality: improved. Qwen translated `kenno` mostly as `sensor` instead of `cell`, which is much better for this camera context.
* Dropped chunks: no obvious major drops noticed.
* Repetition: no major lookahead-style repetition.
* Problems noticed: first subtitle appears too late. Some append-boundary grammar issues remain, for example “matrix sensors differ and line sensors” instead of “differ from line sensors.”

## Decision

* Keep this direction.
* Session/previous context helps terminology.
* Do not build heavy RAG yet.
* Next work: reduce startup delay and fix append-boundary continuation.
