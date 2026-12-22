from pathlib import Path

import librosa
import librosa.display
import matplotlib
import numpy as np

# Use a backend that works without a graphical display
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.waveform_demo import load_audio


def load_and_resample(audio_path, target_sr=16000):
    """Load mono audio via load_audio and resample to target_sr if needed.

    Returns (y_resampled, orig_sr).
    """
    if target_sr <= 0:
        raise ValueError("Target sample rate must be positive!")

    y, orig_sr = load_audio(audio_path)

    if orig_sr != target_sr:
        y = librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr)

    return np.asarray(y, dtype=np.float32), orig_sr


def _validate_fmax(fmax, sr):
    """Return a validated fmax (defaulting to Nyquist sr / 2)."""
    resolved_fmax = sr / 2 if fmax is None else fmax

    if not (0 < resolved_fmax <= sr / 2):
        raise ValueError("fmax must be in the range (0, sr / 2]!")

    return resolved_fmax


def compute_mel_db(y, sr, n_fft=1024, hop_length=256, n_mels=80, fmax=None):
    """Compute a power Mel-spectrogram in decibels (ref=np.max)."""
    y = np.asarray(y, dtype=np.float32)

    if y.ndim != 1 or y.size == 0:
        raise ValueError("Audio signal must be a non-empty 1D array!")

    if sr <= 0:
        raise ValueError("Sample rate must be positive!")

    if n_fft <= 0:
        raise ValueError("n_fft must be positive!")

    if hop_length <= 0:
        raise ValueError("hop_length must be positive!")

    if n_mels <= 0:
        raise ValueError("n_mels must be positive!")

    resolved_fmax = _validate_fmax(fmax, sr)

    mel_power = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmax=resolved_fmax,
    )
    mel_db = librosa.power_to_db(mel_power, ref=np.max)

    return mel_db


def plot_mel_spectrogram(
    mel_db,
    sr,
    hop_length,
    output_path,
    fmax=None,
    title="Mel-Spectrogram",
    vmin=-80.0,
    vmax=0.0,
):
    """Plot a single Mel-spectrogram (dB) and save it as a PNG."""
    mel_db = np.asarray(mel_db)

    if mel_db.ndim != 2 or mel_db.size == 0:
        raise ValueError("Mel-spectrogram must be a non-empty 2D array!")

    if sr <= 0:
        raise ValueError("Sample rate must be positive!")

    if hop_length <= 0:
        raise ValueError("hop_length must be positive!")

    resolved_fmax = _validate_fmax(fmax, sr)

    if vmin >= vmax:
        raise ValueError("vmin must be strictly less than vmax!")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4))

    img = librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        fmax=resolved_fmax,
        vmin=vmin,
        vmax=vmax,
        ax=ax,
    )

    fig.colorbar(img, ax=ax, format="%+2.0f dB", label="Power (dB)")
    ax.set_title(title)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Frequency (Hz)")

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    return output_path


def plot_voice_comparison(
    mel_db_first,
    mel_db_second,
    sr,
    hop_length,
    output_path,
    fmax=None,
    labels=("CMU ARCTIC (arctic_a0001)", "My Voice (my_voice)"),
    title="Mel-Spectrogram Comparison",
    vmin=-80.0,
    vmax=0.0,
):
    """Plot two Mel-spectrograms side by side with shared frequency and dB scales."""
    mel_db_first = np.asarray(mel_db_first)
    mel_db_second = np.asarray(mel_db_second)

    for mel_db in (mel_db_first, mel_db_second):
        if mel_db.ndim != 2 or mel_db.size == 0:
            raise ValueError("Each Mel-spectrogram must be a non-empty 2D array!")

    if mel_db_first.shape[0] != mel_db_second.shape[0]:
        raise ValueError("Both Mel-spectrograms must have the same number of Mel bands!")

    if sr <= 0:
        raise ValueError("Sample rate must be positive!")

    if hop_length <= 0:
        raise ValueError("hop_length must be positive!")

    resolved_fmax = _validate_fmax(fmax, sr)

    if vmin >= vmax:
        raise ValueError("vmin must be strictly less than vmax!")

    if len(labels) != 2:
        raise ValueError("labels must contain exactly two titles!")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 4.5),
        sharey=True,
        constrained_layout=True,
    )

    last_img = None
    for ax, mel_db, label in zip(axes, (mel_db_first, mel_db_second), labels):
        last_img = librosa.display.specshow(
            mel_db,
            sr=sr,
            hop_length=hop_length,
            x_axis="time",
            y_axis="mel",
            fmax=resolved_fmax,
            vmin=vmin,
            vmax=vmax,
            ax=ax,
        )
        ax.set_title(label)
        ax.set_xlabel("Time (seconds)")

    axes[0].set_ylabel("Frequency (Hz)")
    axes[1].set_ylabel("")
    fig.colorbar(last_img, ax=axes, format="%+2.0f dB", label="Power (dB)")
    fig.suptitle(title)

    fig.savefig(output_path)
    plt.close(fig)

    return output_path


def _print_mel_info(label, audio_path, orig_sr, target_sr, mel_db):
    print(f"\n----- {label} -----")
    print("File:", audio_path)
    print(f"Sample Rate: {orig_sr} Hz -> {target_sr} Hz")
    print("Mel-Spectrogram Shape:", mel_db.shape)
    print("Min dB:", f"{float(np.min(mel_db)):.2f} dB")
    print("Max dB:", f"{float(np.max(mel_db)):.2f} dB")


def main():
    arctic_path = Path("samples/arctic_a0001.wav")
    my_voice_path = Path("samples/my_voice.wav")
    arctic_output = Path("outputs/mel_arctic.png")
    comparison_output = Path("outputs/mel_comparison.png")

    target_sr = 16000
    n_fft = 1024
    hop_length = 256
    n_mels = 80
    fmax = target_sr / 2

    y_arctic, arctic_orig_sr = load_and_resample(arctic_path, target_sr=target_sr)
    mel_arctic = compute_mel_db(
        y_arctic,
        sr=target_sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmax=fmax,
    )
    _print_mel_info("CMU ARCTIC MEL-SPECTROGRAM", arctic_path, arctic_orig_sr, target_sr, mel_arctic)

    saved_arctic = plot_mel_spectrogram(
        mel_arctic,
        sr=target_sr,
        hop_length=hop_length,
        output_path=arctic_output,
        fmax=fmax,
        title=f"Mel-Spectrogram — arctic_a0001 (n_mels={n_mels}, n_fft={n_fft})",
    )
    print("\nArctic Mel-spectrogram saved:", saved_arctic)

    if not my_voice_path.is_file():
        print(
            f"\nComparison skipped: {my_voice_path} not found yet. "
            "Record the same sentence as arctic_a0001.wav to generate "
            f"{comparison_output}."
        )
        return

    y_mine, mine_orig_sr = load_and_resample(my_voice_path, target_sr=target_sr)
    mel_mine = compute_mel_db(
        y_mine,
        sr=target_sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmax=fmax,
    )
    _print_mel_info("MY VOICE MEL-SPECTROGRAM", my_voice_path, mine_orig_sr, target_sr, mel_mine)

    saved_comparison = plot_voice_comparison(
        mel_arctic,
        mel_mine,
        sr=target_sr,
        hop_length=hop_length,
        output_path=comparison_output,
        fmax=fmax,
        labels=("CMU ARCTIC (arctic_a0001)", "My Voice (my_voice)"),
        title=(
            f"Voice Mel-Spectrogram Comparison "
            f"(sr={target_sr} Hz, n_mels={n_mels}, n_fft={n_fft}, hop={hop_length})"
        ),
    )
    print("\nVoice comparison saved:", saved_comparison)


if __name__ == "__main__":
    main()
