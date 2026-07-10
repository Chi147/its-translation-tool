# Test notes

Run: 20260706_065439_streaming_fw_browser_realtime_append_test

## What changed

* Added per-run logging folder and log files.
* No intended change to ASR, Qwen prompt, segmentation, or subtitle logic.

## Audio/source

* 5-minute Finnish podcast/interview audio about digital resilience.

## Result

* Latency: started acceptable, around 7–9s, but delay kept growing badly. Later backlog reached 80–90s+.
* Translation quality: mixed. Some parts sounded natural, but many sentences became awkward because chunks were too small/stale.
* Dropped chunks: no clear major dropped chunk in this sample, but output became misaligned because translation lagged behind ASR.
* Repetition: yes. Examples: `or or`, repeated `hardware failures`, repeated `also/as well`.
* Problems noticed: Qwen sometimes translated lookahead content too early; tiny chunks caused unnatural append-only English; backlog made translations stale.

## Decision

* Modify.
* Keep the logging system.
* Reject this run as a good realtime result.
* Next fix should focus on backlog control, lookahead leakage, and avoiding tiny weak chunks.
