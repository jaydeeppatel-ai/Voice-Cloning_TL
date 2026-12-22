import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from src.mel_demo import (
    compute_mel_db,
    load_and_resample,
    plot_mel_spectrogram,
    plot_voice_comparison,
)


class TestMelDemo(unittest.TestCase):

    def _make_sine(self, freq=440.0, sr=16000, duration=1.0, amplitude=0.5):
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        return amplitude * np.sin(2 * np.pi * freq * t)

    def _write_pcm_wav(self, path, y, sr):
        pcm = np.clip(y * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

    # Test 1: Output shape and 0.0 dB peak on a non-silent signal
    def test_mel_shape_and_peak_db(self):
        sr = 16000
        n_fft = 1024
        hop_length = 256
        n_mels = 80
        y = self._make_sine(freq=440.0, sr=sr, duration=1.0)

        mel_db = compute_mel_db(
            y,
            sr=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )

        expected_frames = 1 + len(y) // hop_length
        self.assertEqual(mel_db.ndim, 2)
        self.assertEqual(mel_db.shape, (n_mels, expected_frames))
        self.assertAlmostEqual(float(np.max(mel_db)), 0.0, places=5)

    # Test 2: Low-frequency sine peaks strictly below high-frequency sine
    def test_mel_frequency_ordering(self):
        sr = 16000
        n_fft = 1024
        hop_length = 256
        n_mels = 80

        y_low = self._make_sine(freq=250.0, sr=sr, duration=1.0)
        y_high = self._make_sine(freq=2000.0, sr=sr, duration=1.0)

        mel_low = compute_mel_db(y_low, sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
        mel_high = compute_mel_db(y_high, sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)

        low_band = int(np.argmax(np.mean(mel_low, axis=1)))
        high_band = int(np.argmax(np.mean(mel_high, axis=1)))

        self.assertLess(low_band, high_band)

    # Test 3: Integer lists and arrays are cast to float32 cleanly
    def test_integer_and_list_inputs(self):
        sr = 16000
        n_fft = 256
        hop_length = 64
        n_mels = 40
        list_signal = [0, 1, 0, -1] * 300
        int_array = np.array(list_signal, dtype=np.int16)

        for signal in (list_signal, int_array):
            with self.subTest(signal_type=type(signal).__name__):
                mel_db = compute_mel_db(
                    signal,
                    sr=sr,
                    n_fft=n_fft,
                    hop_length=hop_length,
                    n_mels=n_mels,
                )
                self.assertEqual(mel_db.shape, (n_mels, 1 + len(signal) // hop_length))
                self.assertAlmostEqual(float(np.max(mel_db)), 0.0, places=5)

    # Test 4: Resampling a 44.1 kHz synthetic WAV down to 16 kHz
    def test_load_and_resample(self):
        orig_sr = 44100
        target_sr = 16000
        y_orig = self._make_sine(freq=440.0, sr=orig_sr, duration=0.25)

        with tempfile.TemporaryDirectory() as folder:
            wav_path = Path(folder) / "mic_44k.wav"
            self._write_pcm_wav(wav_path, y_orig, orig_sr)

            y_resampled, reported_orig_sr = load_and_resample(wav_path, target_sr=target_sr)

            self.assertEqual(reported_orig_sr, orig_sr)
            self.assertEqual(y_resampled.dtype, np.float32)
            self.assertAlmostEqual(len(y_resampled), int(target_sr * 0.25), delta=2)

        with self.assertRaises(ValueError):
            load_and_resample("samples/missing.wav", target_sr=0)

    # Test 5: ValueError validation in compute_mel_db
    def test_compute_invalid_inputs(self):
        sr = 16000
        y = self._make_sine(sr=sr, duration=0.1)

        for invalid_y in (np.array([]), np.zeros((2, 10))):
            with self.subTest(y_shape=invalid_y.shape):
                with self.assertRaises(ValueError):
                    compute_mel_db(invalid_y, sr)

        for invalid_sr in (0, -16000):
            with self.subTest(sr=invalid_sr):
                with self.assertRaises(ValueError):
                    compute_mel_db(y, invalid_sr)

        for invalid_n_fft in (0, -512):
            with self.subTest(n_fft=invalid_n_fft):
                with self.assertRaises(ValueError):
                    compute_mel_db(y, sr, n_fft=invalid_n_fft)

        for invalid_hop in (0, -128):
            with self.subTest(hop_length=invalid_hop):
                with self.assertRaises(ValueError):
                    compute_mel_db(y, sr, hop_length=invalid_hop)

        for invalid_n_mels in (0, -40):
            with self.subTest(n_mels=invalid_n_mels):
                with self.assertRaises(ValueError):
                    compute_mel_db(y, sr, n_mels=invalid_n_mels)

        for invalid_fmax in (0, -500, sr / 2 + 1, float("nan")):
            with self.subTest(fmax=invalid_fmax):
                with self.assertRaises(ValueError):
                    compute_mel_db(y, sr, fmax=invalid_fmax)

    # Test 6: ValueError validation in plotting helpers
    def test_plot_invalid_inputs(self):
        sr = 16000
        hop_length = 256
        valid_mel = np.zeros((40, 10), dtype=np.float32)
        other_mels = np.zeros((80, 10), dtype=np.float32)

        with tempfile.TemporaryDirectory() as folder:
            out_single = Path(folder) / "no_single" / "mel.png"
            out_cmp = Path(folder) / "no_cmp" / "cmp.png"

            for bad_mel in (np.array([1.0, 2.0]), np.empty((0, 0)), np.empty((40, 0))):
                with self.subTest(bad_shape=bad_mel.shape):
                    with self.assertRaises(ValueError):
                        plot_mel_spectrogram(bad_mel, sr, hop_length, out_single)
                    with self.assertRaises(ValueError):
                        plot_voice_comparison(bad_mel, valid_mel, sr, hop_length, out_cmp)
                    with self.assertRaises(ValueError):
                        plot_voice_comparison(valid_mel, bad_mel, sr, hop_length, out_cmp)

            with self.assertRaises(ValueError):
                plot_voice_comparison(valid_mel, other_mels, sr, hop_length, out_cmp)

            for bad_sr in (0, -16000):
                with self.assertRaises(ValueError):
                    plot_mel_spectrogram(valid_mel, bad_sr, hop_length, out_single)
                with self.assertRaises(ValueError):
                    plot_voice_comparison(valid_mel, valid_mel, bad_sr, hop_length, out_cmp)

            for bad_hop in (0, -64):
                with self.assertRaises(ValueError):
                    plot_mel_spectrogram(valid_mel, sr, bad_hop, out_single)
                with self.assertRaises(ValueError):
                    plot_voice_comparison(valid_mel, valid_mel, sr, bad_hop, out_cmp)

            for bad_fmax in (0, sr / 2 + 100):
                with self.assertRaises(ValueError):
                    plot_mel_spectrogram(valid_mel, sr, hop_length, out_single, fmax=bad_fmax)
                with self.assertRaises(ValueError):
                    plot_voice_comparison(valid_mel, valid_mel, sr, hop_length, out_cmp, fmax=bad_fmax)

            with self.assertRaises(ValueError):
                plot_mel_spectrogram(valid_mel, sr, hop_length, out_single, vmin=0, vmax=-80)
            with self.assertRaises(ValueError):
                plot_voice_comparison(valid_mel, valid_mel, sr, hop_length, out_cmp, vmin=0, vmax=0)
            with self.assertRaises(ValueError):
                plot_voice_comparison(valid_mel, valid_mel, sr, hop_length, out_cmp, labels=("Only One",))

            self.assertFalse(out_single.parent.exists())
            self.assertFalse(out_cmp.parent.exists())

    # Test 7: PNG creation for single Mel and two-voice comparison (Path and str)
    def test_plot_outputs_path_and_str(self):
        sr = 16000
        n_fft = 1024
        hop_length = 256
        n_mels = 80
        mel_a = compute_mel_db(
            self._make_sine(freq=440.0, sr=sr, duration=0.4),
            sr=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )
        mel_b = compute_mel_db(
            self._make_sine(freq=880.0, sr=sr, duration=0.6),
            sr=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )

        with tempfile.TemporaryDirectory() as folder:
            single_path = Path(folder) / "single_dir" / "mel_path.png"
            single_str = str(Path(folder) / "single_str_dir" / "mel_str.png")
            cmp_path = Path(folder) / "cmp_dir" / "cmp_path.png"
            cmp_str = str(Path(folder) / "cmp_str_dir" / "cmp_str.png")

            for output in (single_path, single_str):
                with self.subTest(single=output):
                    saved = plot_mel_spectrogram(mel_a, sr, hop_length, output)
                    self.assertTrue(saved.is_file())
                    self.assertGreater(saved.stat().st_size, 0)

            for output in (cmp_path, cmp_str):
                with self.subTest(comparison=output):
                    saved = plot_voice_comparison(mel_a, mel_b, sr, hop_length, output)
                    self.assertTrue(saved.is_file())
                    self.assertGreater(saved.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
