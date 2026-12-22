# Project Progress — Voice Cloning & Speech Synthesis Studio

- **Current Week:** Week 1 (12 Dec – 18 Dec; pausing 21–22 Dec for full Week 1 understanding reset & demo prep) — Sound Waves, Sampling Rate, FFT & Mel-Spectrograms
- **Target Deadline:** 10 January (buffer: 9–10 January; target finish: 8 January)
- **Last Commit Date:** 2026-12-20 (`11fd5a5` on `jaydeeppatel-ai-week1-spectrogram`; PR #77 merged into `upstream/jaydeeppatel-ai` on 2026-12-22 as `d23637d`)

## Done
- Forked `kkBansal1503/Voice-Cloning_TL` as `jaydeeppatel-ai/Voice-Cloning_TL` and cloned into `/home/jaydeep/TL/Voice_Cloning`
- Configured `upstream`, created `.gitignore`, `PROGRESS.md`, and `NOTES.md`, and opened Part 1 PR #16 (`jaydeeppatel-ai` → `kkBansal1503:main`, merged)
- **Mentor confirmed workflow (2026-12-16):** All future PRs target `jaydeeppatel-ai` (never `main`) using branches named `jaydeeppatel-ai-<topic>` branched from `upstream/jaydeeppatel-ai`. Standard folder layout: `src/`, `notebooks/`, `samples/`, `tests/`.
- Verified local environment: Linux x86_64, 15 GiB RAM, CPU-only (no local NVIDIA GPU), Python 3.14.10 (`uv` available)
- Completed Week 1, Step 1 (code, tests & PR #55 merged 2026-12-17):
  - `samples/arctic_a0001.wav` (`16,000 Hz`, `62,081` samples, `3.88 s`), `src/waveform_demo.py`, `tests/test_waveform_demo.py` (6 tests passing)
- Completed Week 1, Step 2 (2026-12-20 — Frequency domain, FFT & STFT):
  - `src/spectrogram_demo.py` (`compute_stft_db`, `plot_stft_spectrogram`, `main`) and `tests/test_spectrogram_demo.py` (6 tests; 12/12 passing)
  - Generated linear STFT spectrograms (`outputs/stft_linear.png`, `stft_linear_nfft512.png`, `stft_linear_nfft4096.png`)
  - Committed `11fd5a5` on `jaydeeppatel-ai-week1-spectrogram` and merged PR #77 into `upstream/jaydeeppatel-ai` on 2026-12-22 (`d23637d`)
- Verified laptop microphone works properly (`2026-12-21`), implemented `src/mel_demo.py` + `tests/test_mel_demo.py` (7 tests; 19/19 project tests passing) on `jaydeeppatel-ai-week1-mel` (fast-forwarded onto `upstream/jaydeeppatel-ai`)

## In Progress
- **Week 1 Understanding Reset & Interview Prep (starting 2026-12-22):**
  - Watch 3Blue1Brown (Fourier Transform) & Valerio Velardo (Waveform, STFT, Mel-Spectrograms) for intuition
  - Trace `outputs/` plots side-by-side and review `src/` data flow without AI shortcuts
  - Record `samples/my_voice.wav` (same sentence as `arctic_a0001.wav`) and run `src/mel_demo.py` + `unittest`
  - Complete 4-round Interview Bootcamp + Week 1 `README.md` update + 2-minute demo rehearsal

## Next
1. Week 1 Understanding Reset (Rounds 1–4) + verify & commit `jaydeeppatel-ai-week1-mel` + update `README.md`
2. Week 2: Zero-shot voice cloning MVP on Google Colab (T4 GPU)
3. Week 3: Gradio studio UI (`noisereduce` + side-by-side spectrogram comparison)
4. Week 4 (by 8 Jan): Responsible AI watermark/notice, polish, tests, docs, and 2-minute demo video

## Blockers / Open Questions
- Optional follow-up: record `samples/my_voice.wav` (same sentence as `arctic_a0001.wav`) to generate the side-by-side `outputs/mel_comparison.png` plot (`src/mel_demo.py` skips comparison gracefully when missing).
