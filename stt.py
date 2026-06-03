from faster_whisper import WhisperModel

print("Loading Whisper Model...")

model = WhisperModel(
    "small.en",
    device="cpu",
    compute_type="int8"
)

print("Whisper Model Loaded")


def transcribe_audio(filename="temp.wav"):
    print("Transcribing...")

    segments, info = model.transcribe(
        filename,
        language="en",
        beam_size=3,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        condition_on_previous_text=False,
    )

    parts = []
    logprobs = []

    for segment in segments:
        text = segment.text.strip()
        if text:
            parts.append(text)
        if hasattr(segment, "avg_logprob") and segment.avg_logprob is not None:
            logprobs.append(segment.avg_logprob)

    text = " ".join(parts).strip()
    avg_logprob = sum(logprobs) / len(logprobs) if logprobs else None

    print("You:", text)
    return text, avg_logprob