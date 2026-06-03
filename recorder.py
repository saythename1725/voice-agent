import numpy as np
import sounddevice as sd
import torch
from scipy.io.wavfile import write
from silero_vad import load_silero_vad, VADIterator

torch.set_num_threads(1)

SAMPLE_RATE = 16000
DEVICE_ID = 1          # change only if needed
CHUNK_SIZE = 512       # 32 ms at 16 kHz
PRE_BUFFER_SECONDS = 1.0
MIN_SILENCE_MS = 700
SPEECH_PAD_MS = 200
VAD_THRESHOLD = 0.5

print("Loading Silero VAD...")
vad_model = load_silero_vad()
vad_iterator = VADIterator(
    vad_model,
    threshold=VAD_THRESHOLD,
    sampling_rate=SAMPLE_RATE,
    min_silence_duration_ms=MIN_SILENCE_MS,
    speech_pad_ms=SPEECH_PAD_MS,
)
print("Silero VAD loaded.")


def _to_1d_tensor(frame: np.ndarray) -> torch.Tensor:
    frame = np.asarray(frame, dtype=np.float32).reshape(-1)
    return torch.from_numpy(frame)


def record_audio(filename="temp.wav"):
    print("\nListening...")

    vad_iterator.reset_states()

    pre_buffer = []
    pre_buffer_max = max(1, int(PRE_BUFFER_SECONDS * SAMPLE_RATE / CHUNK_SIZE))
    captured = []
    speech_started = False

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            device=DEVICE_ID,
            dtype="float32",
            blocksize=CHUNK_SIZE,
        ) as stream:

            while True:
                frame, overflowed = stream.read(CHUNK_SIZE)
                if overflowed:
                    print("Warning: input overflow")

                frame = np.asarray(frame, dtype=np.float32).reshape(-1)

                pre_buffer.append(frame.copy())
                if len(pre_buffer) > pre_buffer_max:
                    pre_buffer.pop(0)

                vad_event = vad_iterator(_to_1d_tensor(frame), return_seconds=False)

                started_now = False

                if vad_event and "start" in vad_event and not speech_started:
                    speech_started = True
                    started_now = True
                    print("Speech detected!")
                    captured.extend(pre_buffer)
                    pre_buffer.clear()

                if speech_started and not started_now:
                    captured.append(frame.copy())

                if vad_event and "end" in vad_event and speech_started:
                    print("End of speech detected")
                    break

    except Exception as e:
        print("Recording error:", e)
        return False

    if not captured:
        print("No speech detected")
        return False

    audio = np.concatenate(captured, axis=0)
    audio = np.clip(audio, -1.0, 1.0)
    audio_int16 = (audio * 32767).astype(np.int16)

    write(filename, SAMPLE_RATE, audio_int16)

    print("Recording complete")
    return True