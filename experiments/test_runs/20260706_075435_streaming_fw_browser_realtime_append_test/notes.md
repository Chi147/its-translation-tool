# Test notes

Run: 20260706_075435_streaming_fw_browser_realtime_append_test

## What changed

* Same bigger Qwen chunk settings.
* `QWEN_LOOKAHEAD_WORDS = 0`.
* New audio topic: camera/sensor technology.

## Audio/source

* Finnish lecture audio about camera techniques, image sensors, matrix sensors, line sensors, and machine vision cameras.

## Result

* Latency: successful enough. Startup was slow, but after that most chunks appeared with small realtime delay.
* Translation quality: mixed. General sentence structure was understandable, but technical terminology was weak.
* Dropped chunks: no obvious major dropped chunks noticed.
* Repetition: not much lookahead-style repetition.
* Problems noticed: `kenno` was translated too literally as `cell`; in this context it should usually be `sensor` or `image sensor`. ASR also produced errors like `kinnon`, `Kiennohan`, `kennu`, and `viivakenna`, which affected translation.

## Decision

* Keep / modify: Modify.
* Keep the current timing/chunking settings.
* Add a very small camera-domain glossary to the Qwen prompt.
* Next focus should be terminology correction, not latency.
