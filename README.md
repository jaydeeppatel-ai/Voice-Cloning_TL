# Voice Cloning & Speech Synthesis Studio

Learning and building a voice cloning & speech synthesis pipeline step by step, starting with core digital audio DSP fundamentals before moving to zero-shot voice cloning (Week 2), a Gradio studio UI (Week 3), and responsible-AI safeguards & final polish (Week 4).

## Project Structure

```text
src/
  waveform_demo.py      # Load mono audio, compute stats, save waveform plot
  spectrogram_demo.py   # Compute & plot linear STFT spectrograms (dB)
  mel_demo.py           # Resample clips, compute Mel-spectrograms & compare voices
tests/
  test_waveform_demo.py
  test_spectrogram_demo.py
  test_mel_demo.py
samples/
  arctic_a0001.wav      # CMU ARCTIC reference clip (16 kHz mono, 3.88 s)
  my_voice.wav          # Matching personal voice sample (48 kHz stereo -> resampled to 16 kHz, 4.75 s)
notebooks/              # Planned Colab notebooks (Week 2+)
outputs/                # Generated PNG plots (gitignored)
```

Both sample clips speak the same sentence: *"Author of the danger trail, Philip Steels, etc."*

## Week 1 — Audio Fundamentals & Visualization (Done)

- **Step 1 — Waveform & Basic Audio Stats (`src/waveform_demo.py`):** preserves native sample rate (`sr=None`, `mono=True`), computes Nyquist limit, duration, peak, and RMS amplitude, and saves `outputs/waveform.png`.
- **Step 2 — Linear STFT Spectrogram (`src/spectrogram_demo.py`):** casts inputs to `float32`, validates parameters upfront, computes magnitude STFT in dB (`ref=np.max`), and saves `outputs/stft_linear.png` (plus optional `n_fft=512` vs. `4096` comparisons).
- **Step 3 — Mel-Spectrogram & Two-Voice Comparison (`src/mel_demo.py`):** resamples mismatched sample rates to a common `16,000 Hz`, computes 80-band power Mel-spectrograms in dB (`ref=np.max`), and saves `outputs/mel_arctic.png` and a shared-scale side-by-side comparison `outputs/mel_comparison.png` (`0–8000 Hz`, `-80` to `0 dB`).

## Quickstart

Run locally from the repository root using the project virtual environment (`.venv`):

```bash
# Step 1: Waveform & stats
.venv/bin/python -m src.waveform_demo

# Step 2: Linear STFT spectrogram
.venv/bin/python -m src.spectrogram_demo

# Step 3: Mel-spectrogram & side-by-side voice comparison
.venv/bin/python -m src.mel_demo

# Run all unit tests (19 tests)
.venv/bin/python -m unittest discover -s tests -v
```

Generated plots are saved under `outputs/` (ignored by git).

## Roadmap

- **Week 1:** Sound waves, sampling rate, FFT/STFT, Mel-spectrograms, and voice comparison ✅
- **Week 2:** Zero-shot voice cloning MVP on Google Colab (T4 GPU)
- **Week 3:** Gradio studio UI (`noisereduce` + side-by-side spectrogram comparison)
- **Week 4:** Responsible AI notice/watermark, polish, documentation, and demo video

## Notes & Progress

See [PROGRESS.md](PROGRESS.md) for milestone tracking and [NOTES.md](NOTES.md) for environment details, issues hit, and key learnings. See [Contribute.md](Contribute.md) for the fork-and-branch PR workflow.
