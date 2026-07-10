# Test notes

Run: 20260706_073818_streaming_fw_browser_realtime_append_test

## What changed

* Increased Qwen chunk size.
* Disabled lookahead: `QWEN_LOOKAHEAD_WORDS = 0`.
* Kept same model and prompt.

## Audio/source

* 5-minute Finnish podcast/interview audio about digital resilience.

## Result

* Latency: felt better than the log suggests. Logged delay grows very high, but this may be a logging/state bug from `pending_open_time`.
* Translation quality: much better. Larger chunks gave more natural English.
* Dropped chunks: no obvious major drops noticed.
* Repetition: much less than previous test. Lookahead-related repetition mostly fixed.
* Problems noticed: ASR still makes name/word errors. Some sentences are still awkward, but much better than tiny-chunk version. Delay logging is unreliable.

## Decision

* Modify.
* Keep bigger chunks and `QWEN_LOOKAHEAD_WORDS = 0`.
* Next fix: correct `pending_open_time` / latency logging before changing prompt again.
