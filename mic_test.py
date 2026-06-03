import sounddevice as sd
import numpy as np

DEVICE = 1

info = sd.query_devices(DEVICE)

print(info)

sr = int(info["default_samplerate"])

print("Using sample rate:", sr)

while True:

    audio = sd.rec(
        sr,
        samplerate=sr,
        channels=1,
        dtype='int16',
        device=DEVICE
    )

    sd.wait()

    print("Volume:", np.abs(audio).mean())