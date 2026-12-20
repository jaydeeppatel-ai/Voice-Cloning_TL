from pathlib import Path

import librosa
import librosa.display
import matplotlib
import numpy as np

# Use a backend that works without a graphical display
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.waveform_demo import load_audio


def compute_stft_db(y, sr, n_fft=1024, hop_length=256):
    """Compute a linear STFT magnitude spectrogram in decibels (ref=np.max)."""
    y = np.asarray(y, dtype=np.float32)

    if y.ndim != 1 or y.size == 0:
        raise ValueError("Audio signal must be a non-empty 1D array!")

    if sr <= 0:
        raise ValueError("Sample rate must be positive!")

    if n_fft <= 0:
        raise ValueError("n_fft must be positive!")

    if hop_length <= 0:
        raise ValueError("hop_length must be positive!")

    stft = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(stft)
    S_db = librosa.amplitude_to_db(magnitude, ref=np.max)

    return S_db


def plot_stft_spectrogram(
    S_db,
    sr,
    hop_length,
    output_path,
    title="Linear STFT Spectrogram",
):
    """Plot a linear STFT spectrogram (dB) and save it as a PNG."""
    S_db = np.asarray(S_db)

    if S_db.ndim != 2 or S_db.size == 0:
        raise ValueError("Spectrogram must be a non-empty 2D array!")

    if sr <= 0:
        raise ValueError("Sample rate must be positive!")

    if hop_length <= 0:
        raise ValueError("hop_length must be positive!")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4))

    img = librosa.display.specshow(
        S_db,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="linear",
        ax=ax,
    )

    fig.colorbar(img, ax=ax, format="%+2.0f dB", label="Magnitude (dB)")
    ax.set_title(title)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Frequency (Hz)")

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    return output_path


def main():
    audio_path = Path("samples/arctic_a0001.wav")
    output_path = Path("outputs/stft_linear.png")
    n_fft = 1024
    hop_length = 256

    y, sr = load_audio(audio_path)
    S_db = compute_stft_db(y, sr, n_fft=n_fft, hop_length=hop_length)

    freq_bin_spacing = sr / n_fft

    print("\n----- STFT SPECTROGRAM INFORMATION -----")
    print("File:", audio_path)
    print("Sample Rate:", sr, "Hz")
    print("FFT Size (n_fft):", n_fft)
    print("Hop Length:", hop_length)
    print("Spectrogram Shape:", S_db.shape)
    print("Frequency Bin Spacing:", f"{freq_bin_spacing:.3f} Hz")
    print("Min dB:", f"{float(np.min(S_db)):.2f} dB")
    print("Max dB:", f"{float(np.max(S_db)):.2f} dB")

    saved_file = plot_stft_spectrogram(
        S_db,
        sr=sr,
        hop_length=hop_length,
        output_path=output_path,
        title=f"Linear STFT Spectrogram (n_fft={n_fft}, hop_length={hop_length})",
    )

    print("\nSpectrogram saved:", saved_file)


if __name__ == "__main__":
    main()
