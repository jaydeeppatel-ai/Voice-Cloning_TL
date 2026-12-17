
import librosa
import librosa.display
import numpy as np
import matplotlib

# Use a backend that works without a graphical display
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path


def load_audio(audio_path):

    # Convert string paths into Path objects
    audio_path = Path(audio_path)

    if not audio_path.is_file():
        raise FileNotFoundError("Audio file not found!")

    y, sr = librosa.load(
        audio_path,
        sr=None,
        mono=True
    )

    return y, sr


def compute_audio_stats(y, sr):

    if sr <= 0:
        raise ValueError("Sample rate must be positive!")

    number_of_samples = len(y)

    duration = number_of_samples / sr

    peak = np.max(np.abs(y)) if number_of_samples else 0.0

    rms = (
        np.sqrt(np.mean(y ** 2))
        if number_of_samples
        else 0.0
    )

    nyquist = sr / 2

    return {
        "sample_rate_hz": sr,
        "nyquist_hz": nyquist,
        "num_samples": number_of_samples,
        "duration_sec": duration,
        "peak_amplitude": float(peak),
        "rms_amplitude": float(rms)
    }


def print_audio_stats(audio_path, stats):

    print("\n----- AUDIO INFORMATION -----")

    print("File:", audio_path)
    print("Sample Rate:", stats["sample_rate_hz"], "Hz")
    print("Nyquist Frequency:", stats["nyquist_hz"], "Hz")
    print("Number of Samples:", stats["num_samples"])
    print("Duration:", round(stats["duration_sec"], 2), "seconds")
    print("Peak Amplitude:", round(stats["peak_amplitude"], 4))
    print("RMS Amplitude:", round(stats["rms_amplitude"], 4))


def plot_waveform(y, sr, output_path):

    # Convert string paths into Path objects
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.figure(figsize=(10, 4))

    librosa.display.waveshow(y, sr=sr)

    plt.title("Audio Waveform")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")

    plt.grid()
    plt.tight_layout()

    plt.savefig(output_path)
    plt.close()

    return output_path


def main():

    audio_path = Path("samples/arctic_a0001.wav")
    output_path = Path("outputs/waveform.png")

    y, sr = load_audio(audio_path)

    stats = compute_audio_stats(y, sr)

    print_audio_stats(audio_path, stats)

    saved_file = plot_waveform(y, sr, output_path)

    print("\nWaveform saved:", saved_file)


if __name__ == "__main__":
    main()
