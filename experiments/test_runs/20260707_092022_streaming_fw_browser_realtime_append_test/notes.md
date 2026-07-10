# Test notes

Run: 20260707_092022_streaming_fw_browser_realtime_append_test

## What changed

* Added prepared domain glossary routing to the real-time Finnish-to-English subtitle pipeline.
* Created reusable field glossary files under `experiments/glossaries/`, including `machine_vision`, `manufacturing`, and `ai_ml`.
* Python now checks recent committed Finnish ASR text, scores available domain glossaries, selects the most relevant active glossaries, and injects those selected glossary terms into the Qwen translation prompt.
* Kept the existing automatic session glossary system enabled as secondary memory, but the main terminology support in this test came from prepared field glossaries.
* Added logging of `active_domain_glossary_ids` for every Qwen request.

## Audio/source

* Same recorded Finnish camera/machine-vision lecture audio used in previous tests.
* Topic: camera technologies, image sensors, machine vision cameras, matrix/area sensors, line sensors, area-scan cameras, line-scan cameras, production-line imaging.
* This was a development/debugging run, not a final evaluation run, because the glossary seed files were created during the experiment process.

## Result

* Latency:

  * 18 Qwen translation requests were submitted.
  * 18 translations were accepted.
  * 0 translation rejections were shown in the log.
  * Qwen generation time was usually around 2.0–2.7 seconds.
  * Approximate total subtitle delay was mostly around 5–9 seconds.
  * Worst observed approximate total delay in this run was about 9.72 seconds.
  * The previous very large 20+ second delay spike did not appear in this run.

* Translation quality:

  * Major terminology quality improved compared with the pure auto-session-glossary run.
  * The prepared `machine_vision` glossary activated from the beginning of the useful speech.
  * The system correctly translated corrupted or domain-sensitive ASR text such as:

    * `kinnon perusteella` → “based on the sensor”
    * `pääkennotekniikalla` → “main sensor technologies”
    * `kodennäkökameroista` → “machine vision cameras”
    * `matriisikenno` → “area sensor”
    * `viivakenno` → “line sensor”
    * `matriisikamera` → “area-scan camera”
    * `viivakamera` → “line-scan camera”
    * `linjasto` → “production line”
  * This is a clear improvement over the previous run, where similar ASR text was sometimes translated incorrectly as “interest,” “home security cameras,” or “exposure techniques.”

* Dropped chunks:

  * No obvious dropped Qwen translation chunks were visible in the log.
  * All submitted Qwen requests in the logged section were accepted.
  * ASR still produced corrupted Finnish forms and awkward repetitions, but the translation layer handled many of them better because the domain glossary was active.

* Repetition:

  * No major repeated full translation chunks were observed.
  * However, the displayed `subtitle_line` became extremely long because many Qwen outputs were marked `open_partial`, so the backend kept appending to the same subtitle line instead of resetting it by length.
  * This is a display/UX issue rather than a terminology issue.

* Problems noticed:

  * `ai_ml` activated too often together with `machine_vision`, probably because the AI/ML glossary overlaps with machine-vision vocabulary. This may increase prompt size unnecessarily.
  * The current subtitle line reset rule is too dependent on Qwen returning `complete_chunk`. When Qwen returns many `open_partial` chunks, the subtitle line grows too long.
  * Some translations are semantically correct but grammatically awkward because chunks are split mid-thought. Example: “With one” followed by “capture, we capture an image of the entire area at once.”
  * The prepared seed glossaries helped this test, but for thesis/final evaluation they should be frozen before testing on unseen audio to avoid tailoring the system to one recording.

## Decision

* Keep / reject / modify:

  * Keep the prepared domain glossary routing approach.
  * Keep logging `active_domain_glossary_ids`, because it gives useful evidence that the router is working.
  * Modify later: reduce accidental over-activation of unrelated glossaries in a general, non-audio-specific way.
  * Modify later: improve subtitle line reset so the UI does not display a huge accumulated line.
  * Do not add audio-specific ASR mistakes such as `kinnon`, `kennu`, or `kodennäkökameroista` into the official field glossary. Those should be handled by temporary session alias learning, not by the prepared domain glossary.
  * For final thesis evaluation, freeze the field glossaries first and test on unseen audio.
