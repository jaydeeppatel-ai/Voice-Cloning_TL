import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from src.compare_clone import (
    compare_audio_clips,
    main,
    prepare_reference_audio,
)


def _write_pcm16_wav(path, signal, sr, channels=1):
    """Write a float array in [-1, 1] to a 16-bit PCM WAV file."""
    clipped = np.clip(signal, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)

    if channels == 2 and pcm.ndim == 1:
        pcm = np.column_stack((pcm, pcm)).ravel()

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class TestCompareClone(unittest.TestCase):
    def test_prepare_reference_resamples_stereo_trims_and_normalizes(self):
        sr = 44100
        t = np.linspace(0.0, 0.5, int(sr * 0.5), endpoint=False)
        tone = 0.2 * np.sin(2 * np.pi * 440.0 * t)
        silence = np.zeros(int(sr * 0.25), dtype=np.float32)
        raw = np.concatenate([silence, tone, silence])

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_wav = tmp / "stereo_input.wav"
            out_wav = tmp / "nested" / "clean_ref.wav"
            _write_pcm16_wav(src_wav, raw, sr=sr, channels=2)

            meta = prepare_reference_audio(
                src_wav,
                out_wav,
                target_sr=22050,
                trim_silence=True,
                top_db=30.0,
                target_peak=0.9,
            )

            self.assertTrue(out_wav.is_file())
            self.assertEqual(meta["orig_sr"], 44100)
            self.assertEqual(meta["target_sr"], 22050)
            self.assertLess(meta["duration_sec"], meta["orig_duration_sec"])
            self.assertAlmostEqual(meta["peak_amplitude"], 0.9, places=2)

            with wave.open(str(out_wav), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getframerate(), 22050)
                self.assertEqual(wf.getsampwidth(), 2)

    def test_prepare_reference_silent_audio_stays_valid(self):
        sr = 16000
        raw = np.zeros(int(sr * 0.3), dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_wav = tmp / "silent.wav"
            out_wav = tmp / "clean_silent.wav"
            _write_pcm16_wav(src_wav, raw, sr=sr, channels=1)

            meta = prepare_reference_audio(src_wav, out_wav, target_sr=16000)

            self.assertTrue(out_wav.is_file())
            self.assertAlmostEqual(meta["duration_sec"], 0.3, places=2)
            self.assertEqual(meta["peak_amplitude"], 0.0)
            self.assertEqual(meta["rms_amplitude"], 0.0)

    def test_prepare_reference_invalid_inputs_do_not_create_dirs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_wav = tmp / "input.wav"
            out_wav = tmp / "should_not_exist" / "ref.wav"
            _write_pcm16_wav(src_wav, np.zeros(1600, dtype=np.float32), sr=16000)

            with self.assertRaises(ValueError):
                prepare_reference_audio(src_wav, out_wav, target_sr=0)
            with self.assertRaises(ValueError):
                prepare_reference_audio(src_wav, out_wav, top_db=-5)
            with self.assertRaises(ValueError):
                prepare_reference_audio(src_wav, out_wav, target_peak=1.5)
            with self.assertRaises(ValueError):
                prepare_reference_audio(src_wav, out_wav, target_peak=float("nan"))

            self.assertFalse(out_wav.parent.exists())

    def test_prepare_reference_missing_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with self.assertRaises(FileNotFoundError):
                prepare_reference_audio(tmp / "missing.wav", tmp / "out.wav")

    def test_compare_audio_clips_handles_mismatched_rates_and_plots(self):
        sr_ref = 16000
        sr_clone = 24000
        t_ref = np.linspace(0.0, 0.5, int(sr_ref * 0.5), endpoint=False)
        t_clone = np.linspace(0.0, 1.0, int(sr_clone * 1.0), endpoint=False)
        y_ref = 0.4 * np.sin(2 * np.pi * 440.0 * t_ref)
        y_clone = 0.2 * np.sin(2 * np.pi * 440.0 * t_clone)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ref_wav = tmp / "ref.wav"
            clone_wav = tmp / "clone.wav"
            plot_png = tmp / "plots" / "comparison.png"
            _write_pcm16_wav(ref_wav, y_ref, sr=sr_ref)
            _write_pcm16_wav(clone_wav, y_clone, sr=sr_clone)

            report = compare_audio_clips(
                reference_path=ref_wav,
                cloned_path=clone_wav,
                output_plot_path=plot_png,
                target_sr=16000,
                n_mels=80,
                labels=("Ref", "Clone"),
            )

            self.assertTrue(plot_png.is_file())
            self.assertEqual(report["reference"]["orig_sr"], 16000)
            self.assertEqual(report["cloned"]["orig_sr"], 24000)
            self.assertEqual(report["reference"]["mel_shape"][0], 80)
            self.assertEqual(report["cloned"]["mel_shape"][0], 80)
            self.assertAlmostEqual(report["duration_ratio"], 2.0, places=2)
            self.assertAlmostEqual(report["rms_ratio"], 0.5, places=1)

    def test_compare_audio_clips_silent_reference_and_metrics_only(self):
        sr = 16000
        t = np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False)
        y_clone = 0.3 * np.sin(2 * np.pi * 300.0 * t)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ref_wav = tmp / "silent_ref.wav"
            clone_wav = tmp / "clone.wav"
            _write_pcm16_wav(ref_wav, np.zeros_like(t), sr=sr)
            _write_pcm16_wav(clone_wav, y_clone, sr=sr)

            report = compare_audio_clips(
                reference_path=ref_wav,
                cloned_path=clone_wav,
                output_plot_path=None,
            )

            self.assertIsNone(report["plot_path"])
            self.assertIsNone(report["rms_ratio"])
            self.assertAlmostEqual(report["duration_ratio"], 1.0, places=2)

    def test_compare_audio_clips_invalid_labels_no_dir_created(self):
        sr = 16000
        tone = 0.3 * np.sin(2 * np.pi * 440.0 * np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ref_wav = tmp / "ref.wav"
            clone_wav = tmp / "clone.wav"
            out_png = tmp / "never_created" / "cmp.png"
            _write_pcm16_wav(ref_wav, tone, sr=sr)
            _write_pcm16_wav(clone_wav, tone, sr=sr)

            with self.assertRaises(ValueError):
                compare_audio_clips(
                    reference_path=ref_wav,
                    cloned_path=clone_wav,
                    output_plot_path=out_png,
                    labels=("Only one",),
                )

            self.assertFalse(out_png.parent.exists())

    def test_cli_main_creates_plot(self):
        sr = 16000
        tone = 0.3 * np.sin(2 * np.pi * 440.0 * np.linspace(0.0, 0.3, int(sr * 0.3), endpoint=False))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ref_wav = tmp / "ref.wav"
            clone_wav = tmp / "clone.wav"
            out_png = tmp / "cli_cmp.png"
            _write_pcm16_wav(ref_wav, tone, sr=sr)
            _write_pcm16_wav(clone_wav, tone, sr=sr)

            main(["--ref", str(ref_wav), "--clone", str(clone_wav), "--out", str(out_png)])
            self.assertTrue(out_png.is_file())


if __name__ == "__main__":
    unittest.main()
