import sounddevice as sd
import numpy as np
import time

devices = sd.query_devices()

for i, dev in enumerate(devices):

    if dev["max_input_channels"] <= 0:
        continue

    print("\n" + "=" * 60)
    print(f"Testing Device {i}")
    print(dev["name"])

    try:

        sr = int(dev["default_samplerate"])

        print("Stay silent for 3 seconds...")

        audio = sd.rec(
            3 * sr,
            samplerate=sr,
            channels=1,
            dtype="int16",
            device=i
        )

        sd.wait()

        background = np.abs(audio).mean()

        print(f"Background Volume: {background:.2f}")

        print("Speak loudly for 3 seconds...")

        time.sleep(1)

        audio = sd.rec(
            3 * sr,
            samplerate=sr,
            channels=1,
            dtype="int16",
            device=i
        )

        sd.wait()

        speech = np.abs(audio).mean()

        ratio = speech / (background + 1)

        print(f"Speech Volume: {speech:.2f}")
        print(f"Speech/Noise Ratio: {ratio:.2f}")

    except Exception as e:

        print("FAILED:", e)