from RealtimeSTT import AudioToTextRecorder


def on_start():
    print("Recording started")


def on_stop():
    print("Recording stopped")


if __name__ == "__main__":
    recorder = AudioToTextRecorder(
        model="medium",
        language="fi",
        device="cuda",
        compute_type="float16",
        on_recording_start=on_start,
        on_recording_stop=on_stop,
        spinner=False,
    )

    print("Speak Finnish after the recorder is ready.")
    print("Press CTRL+C to stop.")

    try:
        while True:
            text = recorder.text()
            if text:
                print("Transcription:", text)
    except KeyboardInterrupt:
        recorder.shutdown()
        print("\nStopped.")
