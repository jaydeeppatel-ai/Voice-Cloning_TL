# Project Notes — Voice Cloning & Speech Synthesis Studio

Running log of tools used, issues/bugs encountered, fixes, and key learnings (used for final submission notes).

---

## Tools & Environment
- **OS / Hardware:** Linux x86_64, 15 GiB RAM, no local NVIDIA GPU (will use Google Colab T4 GPU for Week 2 model inference, local machine for DSP + UI).
- **Python & Tooling:** Python 3.14.10 + `uv` for isolated virtual environments; Git 2.56.1.
- **Planned Libraries (checked for compatibility):**
  - Week 1: `librosa` (`1.1.0` installed in `.venv`), `matplotlib` (`3.11.2` installed in `.venv`), and Python stdlib `unittest`
  - Week 2 (Colab GPU): `coqui-tts` (Idiap community-maintained fork of Coqui TTS; supports Python 3.9–3.12 on Colab) or OpenVoice
  - Week 3: `gradio` (Python 3.10+) + `noisereduce`

## What Broke & How I Fixed It
- **2026-12-16/17 (`pytest` missing in `.venv`):** `.venv` did not include `pytest`, so tests in `tests/test_waveform_demo.py` were written with Python's built-in `unittest` (`python -m unittest discover -s tests -v`).
- **2026-12-17 (Path handling, headless plotting & test typo):**
  - Passing string paths instead of `Path` objects would fail on `.is_file()` / `.parent`, so `load_audio` and `plot_waveform` now wrap inputs with `Path(...)`.
  - Set `matplotlib.use("Agg")` before importing `matplotlib.pyplot` so plots render safely without a GUI display.
  - Removed a stray `-` typo after `np.zeros(10),` in `test_invalid_sample_rate`.
- **2026-12-20 (`librosa.stft` float requirement & plotting input guards):**
  - Passing integer lists or `int16` arrays to `librosa.stft` raises `librosa.exceptions.ParameterTypeError: Audio data must be floating-point`. Casting `y = np.asarray(y, dtype=np.float32)` in `compute_stft_db` keeps raw integer inputs working.
  - Added upfront validation in `plot_stft_spectrogram` (2D non-empty `S_db`, positive `sr` and `hop_length`) before `mkdir()` so invalid calls fail cleanly without creating empty directories.

## What I Learned
- **2026-12-16 (Week 1, Step 1 — Digital Audio Basics):**
  - Sound waves are pressure variations over time: **amplitude** maps to perceived **loudness**, and **frequency** (Hz) maps to perceived **pitch**.
  - **Sampling rate (`sr`)** is samples per second; the **Nyquist frequency (`sr / 2`)** is the highest frequency captured without aliasing (e.g., `22,050 Hz` captures up to `11,025 Hz`, enough for speech, whereas human hearing reaches ~20 kHz so CDs use `44,100 Hz`).
  - `librosa.load(path)` returns `(y, sr)` where `y` is a 1D NumPy amplitude array and `sr` is the rate. By default it converts to **mono** and resamples to **22,050 Hz** (pass `sr=None` to keep original `sr`). Clip duration is `len(y) / sr`.
- **2026-12-17 (Week 1, Step 1 — `waveform_demo.py` & Unit Testing):**
  - `samples/arctic_a0001.wav` has native `sr = 16,000 Hz` (Nyquist limit `8,000.0 Hz`), `62,081` samples (`3.88 s`), peak amplitude `0.65`, and RMS amplitude `0.0884`.
  - **Peak amplitude** (`max(|y|)`) shows the loudest single instant, whereas **RMS amplitude** ($\sqrt{\text{mean}(y^2)}$) measures average signal energy over time (e.g., for a `0.5`-amplitude sine wave, RMS is approx 0.3536$).
  - Testing audio DSP helpers with synthetic signals (`np.sin`, `np.zeros`) and `tempfile.TemporaryDirectory` keeps unit tests fast and independent of local data files, while testing both `Path` and `str` arguments catches path-type bugs early.
- **2026-12-20 (Week 1, Step 2 — FFT, STFT & Linear Spectrograms):**
  - A single FFT averages frequency content over the whole clip and loses *when* sounds occur; STFT slices audio into overlapping windowed frames (`n_fft` window size, `hop_length` step size).
  - `librosa.stft` returns complex numbers (magnitude + phase) with shape `(1 + n_fft // 2, num_frames)`; `np.abs(...)` extracts magnitude and `librosa.amplitude_to_db(..., ref=np.max)` compresses dynamic range into `-80.00` to `0.00 dB` for readable contrast.
  - Time-frequency trade-off observed on `samples/arctic_a0001.wav`: `n_fft=512` (`31.25 Hz` bins) keeps consonant bursts and silent gaps sharp in time with thicker harmonic bands, `n_fft=1024` (`15.625 Hz` bins, shape `(513, 243)`) balances both, and `n_fft=4096` (`3.906 Hz` bins) gives razor-thin harmonic lines while visibly smearing short transitions across time.
  - On a linear Hz y-axis (`0` to `8,000 Hz`), most vocal harmonics sit crowded at the bottom (`0–1,500 Hz`), motivating the perceptual Mel scale in Step 3.
- **2026-12-22 (Week 1, Step 3 — Mel-Spectrograms & Two-Voice Comparison):**
  - Real mic recordings often arrive at a different sample rate and channel count than dataset clips (`samples/my_voice.wav` is `48,000 Hz` stereo vs. `samples/arctic_a0001.wav` at `16,000 Hz` mono). `load_and_resample` reuses `load_audio` (`mono=True`) and applies `librosa.resample` so both share `16,000 Hz`.
  - Mapping STFT power onto 80 Mel bands (`librosa.feature.melspectrogram` + `librosa.power_to_db(..., ref=np.max)`) expands the lower vocal range where human pitch and formants live, compressing upper frequencies.
  - Using identical `sr`, `n_fft`, `hop_length`, `n_mels`, `fmax`, and fixed color limits (`vmin=-80, vmax=0`) ensures side-by-side plots (`outputs/mel_comparison.png`) reflect speaker/recording differences rather than mismatched scales.
  - Comparing the same sentence (*"Author of the danger trail, Philip Steels, etc."*) showed matching syllable timing across ~`0.2–3.8 s`, distinct harmonic spacing and formant contours, slightly softer energy above ~`5 kHz` in `my_voice.wav`, a short silent lead-in (`~0–0.15 s`), and faint trailing room noise (`~3.8–4.75 s`).
