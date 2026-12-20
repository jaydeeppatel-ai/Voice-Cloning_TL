import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.spectrogram_demo import compute_stft_db, plot_stft_spectrogram


class TestSpectrogramDemo(unittest.TestCase):

    def _make_sine(self, freq=1000.0, sr=16000, duration=1.0, amplitude=0.5):
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        return amplitude * np.sin(2 * np.pi * freq * t)

    # Test 1: Check output shape and 0.0 dB peak on a non-silent signal
    def test_stft_shape_and_peak_db(self):
        sr = 16000
        n_fft = 1024
        hop_length = 256
        y = self._make_sine(freq=440.0, sr=sr, duration=1.0)

        S_db = compute_stft_db(y, sr, n_fft=n_fft, hop_length=hop_length)

        expected_freq_bins = 1 + n_fft // 2
        expected_frames = 1 + len(y) // hop_length

        self.assertEqual(S_db.ndim, 2)
        self.assertEqual(S_db.shape, (expected_freq_bins, expected_frames))
        self.assertAlmostEqual(float(np.max(S_db)), 0.0, places=5)

    # Test 2: Check pure sine wave peak lands in expected frequency bin
    def test_sine_peak_frequency_bin(self):
        sr = 16000
        freq = 1000.0
        n_fft = 1024
        hop_length = 256
        y = self._make_sine(freq=freq, sr=sr, duration=1.0)

        S_db = compute_stft_db(y, sr, n_fft=n_fft, hop_length=hop_length)

        expected_bin = round(freq * n_fft / sr)
        peak_bin = int(np.argmax(np.mean(S_db, axis=1)))

        self.assertEqual(peak_bin, expected_bin)

    # Test 3: Check ValueError on invalid inputs
    def test_invalid_inputs(self):
        sr = 16000
        y = self._make_sine(sr=sr, duration=0.1)

        with self.assertRaises(ValueError):
            compute_stft_db(np.array([]), sr, n_fft=256, hop_length=64)

        for invalid_sr in (0, -16000):
            with self.subTest(sr=invalid_sr):
                with self.assertRaises(ValueError):
                    compute_stft_db(y, invalid_sr, n_fft=256, hop_length=64)

        for invalid_n_fft in (0, -512):
            with self.subTest(n_fft=invalid_n_fft):
                with self.assertRaises(ValueError):
                    compute_stft_db(y, sr, n_fft=invalid_n_fft, hop_length=64)

        for invalid_hop in (0, -128):
            with self.subTest(hop_length=invalid_hop):
                with self.assertRaises(ValueError):
                    compute_stft_db(y, sr, n_fft=256, hop_length=invalid_hop)

    # Test 4: Check spectrogram PNG creation for Path and str output paths
    def test_plot_stft_spectrogram_path_and_str(self):
        sr = 16000
        n_fft = 1024
        hop_length = 256
        y = self._make_sine(freq=1000.0, sr=sr, duration=0.5)
        S_db = compute_stft_db(y, sr, n_fft=n_fft, hop_length=hop_length)

        with tempfile.TemporaryDirectory() as folder:
            path_output = Path(folder) / "nested" / "stft_path.png"
            str_output = str(Path(folder) / "nested_str" / "stft_str.png")

            for output in (path_output, str_output):
                with self.subTest(output=output):
                    saved_file = plot_stft_spectrogram(
                        S_db,
                        sr=sr,
                        hop_length=hop_length,
                        output_path=output,
                    )
                    self.assertTrue(saved_file.is_file())
                    self.assertGreater(saved_file.stat().st_size, 0)


    # Test 5: Check integer list and integer array inputs work in compute_stft_db
    def test_integer_and_list_inputs(self):
        sr = 16000
        n_fft = 256
        hop_length = 64
        list_signal = [0, 1, 0, -1] * 300
        int_array = np.array(list_signal, dtype=np.int16)

        for signal in (list_signal, int_array):
            with self.subTest(signal_type=type(signal).__name__):
                S_db = compute_stft_db(signal, sr, n_fft=n_fft, hop_length=hop_length)
                self.assertEqual(S_db.ndim, 2)
                self.assertEqual(S_db.shape, (1 + n_fft // 2, 1 + len(signal) // hop_length))
                self.assertAlmostEqual(float(np.max(S_db)), 0.0, places=5)

    # Test 6: Check ValueError on invalid inputs in plot_stft_spectrogram
    def test_plot_invalid_inputs(self):
        sr = 16000
        hop_length = 256
        valid_spec = np.zeros((10, 5), dtype=np.float32)

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "should_not_exist" / "stft.png"

            for invalid_spec in (np.array([1.0, 2.0, 3.0]), np.empty((0, 0)), np.empty((10, 0))):
                with self.subTest(shape=invalid_spec.shape):
                    with self.assertRaises(ValueError):
                        plot_stft_spectrogram(invalid_spec, sr, hop_length, output)

            for invalid_sr in (0, -16000):
                with self.subTest(sr=invalid_sr):
                    with self.assertRaises(ValueError):
                        plot_stft_spectrogram(valid_spec, invalid_sr, hop_length, output)

            for invalid_hop in (0, -128):
                with self.subTest(hop_length=invalid_hop):
                    with self.assertRaises(ValueError):
                        plot_stft_spectrogram(valid_spec, sr, invalid_hop, output)

            self.assertFalse(output.parent.exists())


if __name__ == "__main__":
    unittest.main()
