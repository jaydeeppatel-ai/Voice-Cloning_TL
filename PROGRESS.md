# Project Progress — Voice Cloning & Speech Synthesis Studio

- **Current Week:** Week 1 (12 Dec – 18 Dec; wrapping Step 3 cleanly on 20–21 Dec) — Sound Waves, Sampling Rate, FFT & Mel-Spectrograms
- **Target Deadline:** 10 January (buffer: 9–10 January; target finish: 8 January)
- **Last Commit Date:** 2026-12-17 (`0918736` on `jaydeeppatel-ai-week1-audio`; PR #55 merged into `upstream/jaydeeppatel-ai` on 2026-12-17)

## Done
- Forked `kkBansal1503/Voice-Cloning_TL` as `jaydeeppatel-ai/Voice-Cloning_TL` and cloned into `/home/jaydeep/TL/Voice_Cloning`
- Configured `upstream`, created `.gitignore`, `PROGRESS.md`, and `NOTES.md`, and opened Part 1 PR #16 (`jaydeeppatel-ai` → `kkBansal1503:main`, merged)
- **Mentor confirmed workflow (2026-12-16):** All future PRs target `jaydeeppatel-ai` (never `main`) using branches named `jaydeeppatel-ai-<topic>` branched from `upstream/jaydeeppatel-ai`. Standard folder layout: `src/`, `notebooks/`, `samples/`, `tests/`.
- Verified local environment: Linux x86_64, 15 GiB RAM, CPU-only (no local NVIDIA GPU), Python 3.14.10 (`uv` available)
- Completed Week 1, Step 1 (study, code, tests, explain-back & PR #55 merged 2026-12-17):
  - `samples/arctic_a0001.wav` (`16,000 Hz`, `62,081` samples, `3.88 s`), `src/waveform_demo.py`, `tests/test_waveform_demo.py` (6 tests passing)
- Completed Week 1, Step 2 (2026-12-20 — Frequency domain, FFT & STFT):
  - Studied time vs. frequency resolution (`n_fft`, `hop_length`), complex STFT magnitude vs. phase, and decibel scaling (`ref=np.max`, `top_db=80`)
  - Implemented `src/spectrogram_demo.py` (`compute_stft_db`, `plot_stft_spectrogram`, `main`) reusing `load_audio` from `src.waveform_demo`
  - Generated linear STFT spectrograms on `samples/arctic_a0001.wav` (`outputs/stft_linear.png` with `n_fft=1024`, plus `n_fft=512` & `4096` visual comparisons)
  - Added `tests/test_spectrogram_demo.py` (6 tests; all 12/12 project unit tests passing)

## In Progress
- **Week 1, Step 2 Git Checkpoint:** Fetch `upstream`, branch `jaydeeppatel-ai-week1-spectrogram` from `upstream/jaydeeppatel-ai`, commit `src/spectrogram_demo.py`, `tests/test_spectrogram_demo.py`, `PROGRESS.md`, and `NOTES.md`, and open PR to `jaydeeppatel-ai`.
- **Week 1, Step 3 Prep:** Study Mel scale & Mel-spectrograms and verify a live mic recording test.

## Next
1. Git checkpoint for Step 2 (`jaydeeppatel-ai-week1-spectrogram`)
2. Week 1, Step 3: Mel scale & Mel-spectrograms; compare own voice vs. `samples/arctic_a0001.wav` (or a second distinct speaker); update `README.md`; 2-minute demo rehearsal
3. Week 2: Zero-shot voice cloning MVP on Google Colab (T4 GPU)
4. Week 3: Gradio studio UI (`noisereduce` + side-by-side spectrogram comparison)
5. Week 4 (by 8 Jan): Responsible AI watermark/notice, polish, tests, docs, and 2-minute demo video

## Blockers / Open Questions
- PipeWire detects local mic sources (`HiFi__Mic1__source`, `HiFi__Mic2__source`, Bluetooth headset mic); need a quick live test recording before Step 3 to confirm audio captures cleanly and isn't hardware-muted.
