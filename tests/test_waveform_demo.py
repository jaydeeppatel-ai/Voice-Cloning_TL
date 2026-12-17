
import unittest
import numpy as np
import tempfile

from pathlib import Path

from src.waveform_demo import (
    compute_audio_stats,
    load_audio,
    plot_waveform
)


class TestWaveformDemo(unittest.TestCase):

    # Test 1: Check all audio statistics

    def test_audio_stats(self):

        sr = 16000

        t = np.linspace(
            0,
            1,
            sr,
            endpoint=False
        )

        y = 0.5 * np.sin(2 * np.pi * 440 * t)

        stats = compute_audio_stats(y, sr)

        self.assertEqual(stats["sample_rate_hz"], 16000)

        self.assertEqual(stats["nyquist_hz"], 8000.0)

        self.assertEqual(stats["num_samples"], 16000)

        self.assertAlmostEqual(
            stats["duration_sec"],
            1.0,
            places=5
        )

        self.assertAlmostEqual(
            stats["peak_amplitude"],
            0.5,
            places=3
        )

        self.assertAlmostEqual(
            stats["rms_amplitude"],
            0.5 / np.sqrt(2),
            places=3
        )

    # Test 2: Check invalid sample rate

    def test_invalid_sample_rate(self):

        with self.assertRaises(ValueError):
            compute_audio_stats(
                np.zeros(10),
                0
            )

    # Test 3: Check missing audio file

    def test_missing_file(self):

        with self.assertRaises(FileNotFoundError):
            load_audio("samples/missing.wav")

    # Test 4: Check loading audio using a string path

    def test_load_audio_string_path(self):

        sample_file = Path("samples/arctic_a0001.wav")

        if not sample_file.is_file():
            self.skipTest("Sample WAV file not available")

        y, sr = load_audio(str(sample_file))

        self.assertGreater(len(y), 0)
        self.assertEqual(sr, 16000)

    # Test 5: Check waveform image creation

    def test_create_waveform(self):

        sr = 16000
        y = np.zeros(16000)

        with tempfile.TemporaryDirectory() as folder:

            output = Path(folder) / "waveform.png"

            saved_file = plot_waveform(
                y,
                sr,
                output
            )

            self.assertTrue(saved_file.is_file())

            self.assertGreater(
                saved_file.stat().st_size,
                0
            )

    # Test 6: Check waveform using a string output path

    def test_create_waveform_string_path(self):

        sr = 16000
        y = np.zeros(16000)

        with tempfile.TemporaryDirectory() as folder:

            output = str(Path(folder) / "waveform.png")

            saved_file = plot_waveform(
                y,
                sr,
                output
            )

            self.assertTrue(saved_file.is_file())


if __name__ == "__main__":
    unittest.main()
