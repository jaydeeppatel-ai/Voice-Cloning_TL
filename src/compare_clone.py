import argparse
import math
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from src.mel_demo import compute_mel_db, load_and_resample, plot_voice_comparison
from src.waveform_demo import compute_audio_stats, load_audio


def prepare_reference_audio(
    input_path,
    output_path,
    target_sr=22050,
    trim_silence=True,
    top_db=30.0,
    target_peak=0.95,
):
    """Convert a reference clip to clean mono 16-bit PCM WAV for voice cloning.

    Reuses ``load_audio`` (mono downmix), optionally trims leading/trailing
    silence, resamples to ``target_sr``, and peak-normalizes non-silent audio.
    """
    if not math.isfinite(target_sr) or target_sr <= 0:
        raise ValueError("target_sr must be a positive finite number!")

    if not math.isfinite(top_db) or top_db <= 0:
        raise ValueError("top_db must be a positive finite number!")

    if not math.isfinite(target_peak) or not (0 < target_peak <= 1.0):
        raise ValueError("target_peak must be in the range (0, 1.0]!")

    target_sr = int(target_sr)

    y, orig_sr = load_audio(input_path)
    y = np.asarray(y, dtype=np.float32)

    if y.ndim != 1 or y.size == 0:
        raise ValueError("Audio signal must be a non-empty 1D array!")

    orig_duration_sec = len(y) / orig_sr

    if trim_silence and float(np.max(np.abs(y))) > 0.0:
        y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)
        if y_trimmed.size > 0:
            y = y_trimmed

    if orig_sr != target_sr:
        y = librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr)

    peak = float(np.max(np.abs(y)))
    if peak > 0.0:
        y = y * (target_peak / peak)

    y = np.asarray(y, dtype=np.float32)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, y, target_sr, subtype="PCM_16")

    stats = compute_audio_stats(y, target_sr)

    return {
        "output_path": output_path,
        "orig_sr": int(orig_sr),
        "target_sr": target_sr,
        "orig_duration_sec": float(orig_duration_sec),
        "duration_sec": float(stats["duration_sec"]),
        "peak_amplitude": float(stats["peak_amplitude"]),
        "rms_amplitude": float(stats["rms_amplitude"]),
    }


def compare_audio_clips(
    reference_path,
    cloned_path,
    output_plot_path=None,
    target_sr=16000,
    n_fft=1024,
    hop_length=256,
    n_mels=80,
    fmax=None,
    labels=("Reference Voice", "Cloned Voice"),
    title="Reference vs. Cloned Voice — Mel-Spectrogram Comparison",
):
    """Compare reference and cloned WAVs on a shared sample rate and Mel scale."""
    if len(labels) != 2:
        raise ValueError("labels must contain exactly two titles!")

    y_ref, ref_orig_sr = load_and_resample(reference_path, target_sr=target_sr)
    y_clone, clone_orig_sr = load_and_resample(cloned_path, target_sr=target_sr)

    ref_stats = compute_audio_stats(y_ref, target_sr)
    clone_stats = compute_audio_stats(y_clone, target_sr)

    if ref_stats["duration_sec"] <= 0:
        raise ValueError("Reference audio must have positive duration!")

    mel_ref = compute_mel_db(
        y_ref,
        sr=target_sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmax=fmax,
    )
    mel_clone = compute_mel_db(
        y_clone,
        sr=target_sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmax=fmax,
    )

    saved_plot = None
    if output_plot_path is not None:
        saved_plot = plot_voice_comparison(
            mel_ref,
            mel_clone,
            sr=target_sr,
            hop_length=hop_length,
            output_path=output_plot_path,
            fmax=fmax,
            labels=labels,
            title=title,
        )

    duration_ratio = clone_stats["duration_sec"] / ref_stats["duration_sec"]
    rms_ratio = (
        clone_stats["rms_amplitude"] / ref_stats["rms_amplitude"]
        if ref_stats["rms_amplitude"] > 0
        else None
    )

    return {
        "target_sr": int(target_sr),
        "reference": {
            **ref_stats,
            "orig_sr": int(ref_orig_sr),
            "mel_shape": mel_ref.shape,
        },
        "cloned": {
            **clone_stats,
            "orig_sr": int(clone_orig_sr),
            "mel_shape": mel_clone.shape,
        },
        "duration_ratio": float(duration_ratio),
        "rms_ratio": float(rms_ratio) if rms_ratio is not None else None,
        "plot_path": saved_plot,
    }


def print_comparison_report(report):
    """Print a concise summary comparing reference and cloned clips."""
    ref = report["reference"]
    clone = report["cloned"]

    print("\n----- REFERENCE VS. CLONED COMPARISON -----")
    print(f"Shared Comparison Sample Rate: {report['target_sr']} Hz")
    print(
        f"Reference: orig_sr={ref['orig_sr']} Hz, "
        f"duration={ref['duration_sec']:.2f} s, "
        f"peak={ref['peak_amplitude']:.4f}, "
        f"rms={ref['rms_amplitude']:.4f}, "
        f"mel={ref['mel_shape']}"
    )
    print(
        f"Cloned:    orig_sr={clone['orig_sr']} Hz, "
        f"duration={clone['duration_sec']:.2f} s, "
        f"peak={clone['peak_amplitude']:.4f}, "
        f"rms={clone['rms_amplitude']:.4f}, "
        f"mel={clone['mel_shape']}"
    )
    print(f"Duration Ratio (cloned / ref): {report['duration_ratio']:.2f}x")
    if report["rms_ratio"] is not None:
        print(f"RMS Ratio (cloned / ref):      {report['rms_ratio']:.2f}x")
    else:
        print("RMS Ratio (cloned / ref):      N/A (silent reference)")

    if report["plot_path"] is not None:
        print(f"Comparison plot saved:         {report['plot_path']}")


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Compare a reference WAV and a cloned WAV on a shared Mel scale."
    )
    parser.add_argument("--ref", required=True, help="Path to reference WAV file.")
    parser.add_argument("--clone", required=True, help="Path to cloned WAV file.")
    parser.add_argument(
        "--out",
        default="outputs/mel_clone_comparison.png",
        help="Output path for the side-by-side Mel-spectrogram PNG.",
    )
    parser.add_argument(
        "--sr",
        type=int,
        default=16000,
        help="Shared sample rate (Hz) for comparison (default: 16000).",
    )
    parser.add_argument(
        "--ref-label",
        default="Reference Voice",
        help="Title for the reference subplot.",
    )
    parser.add_argument(
        "--clone-label",
        default="Cloned Voice",
        help="Title for the cloned subplot.",
    )
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)

    report = compare_audio_clips(
        reference_path=args.ref,
        cloned_path=args.clone,
        output_plot_path=args.out,
        target_sr=args.sr,
        labels=(args.ref_label, args.clone_label),
    )
    print_comparison_report(report)


if __name__ == "__main__":
    main()
