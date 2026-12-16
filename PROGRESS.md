# Project Progress — Voice Cloning & Speech Synthesis Studio

- **Current Week:** Week 1 (12 Dec – 18 Dec) — Sound Waves, Sampling Rate, FFT & Mel-Spectrograms
- **Target Deadline:** 10 January (buffer: 9–10 January)
- **Last Commit Date:** 2026-12-12 (`2579b53` on `jaydeeppatel-ai`; PR #16 merged on `upstream/jaydeeppatel-ai` as `5344a34`)

## Done
- Forked `kkBansal1503/Voice-Cloning_TL` as `jaydeeppatel-ai/Voice-Cloning_TL` and cloned into `/home/jaydeep/TL/Voice_Cloning`
- Configured `upstream`, created `.gitignore`, `PROGRESS.md`, and `NOTES.md`, and opened Part 1 PR #16 (`jaydeeppatel-ai` → `kkBansal1503:main`)
- **Mentor confirmed workflow (2026-12-16):** PR #16 merged into personal upstream branch `jaydeeppatel-ai`. All future PRs must target `jaydeeppatel-ai` (never `main`) using branches named `jaydeeppatel-ai-<topic>` branched from `upstream/jaydeeppatel-ai`. Use a clean standard folder layout (`src/`, `notebooks/`, `samples/`, `tests/`).
- Verified local environment: Linux x86_64, 15 GiB RAM, CPU-only (no local NVIDIA GPU), Python 3.14.10 (`uv` available)
- Completed Week 1, Step 1 study & understanding check:
  - Amplitude ↔ loudness, frequency ↔ pitch
  - Sampling rate & Nyquist limit (`sr / 2`)
  - `librosa.load()` defaults (mono + 22,050 Hz resample; `sr=None` to preserve original rate) and duration (`len(y) / sr`)
- Completed Week 1, Step 1 coding & tests (2026-12-17):
  - Created branch `jaydeeppatel-ai-week1-audio` from `upstream/jaydeeppatel-ai` and set up `.venv` (`librosa 1.1.0`, `matplotlib 3.11.2`)
  - Added test sample `samples/arctic_a0001.wav` (`16,000 Hz`, `62,081` samples, `3.88 s`)
  - Implemented `src/waveform_demo.py` (`load_audio`, `compute_audio_stats`, `print_audio_stats`, `plot_waveform`) to print stats and save `outputs/waveform.png`
  - Added `tests/test_waveform_demo.py` using `unittest` (6/6 tests passing)

## In Progress
- **Week 1, Step 1 Review & Commit:** Review updated `PROGRESS.md` / `NOTES.md`, do Step 1 explain-back, and commit on `jaydeeppatel-ai-week1-audio`.

## Next
1. Commit `jaydeeppatel-ai-week1-audio` changes and complete Step 1 explain-back
2. Week 1, Step 2: Frequency domain, FFT & STFT
3. Week 1, Step 3: Mel scale & Mel-spectrograms; compare own voice vs. another voice (CMU ARCTIC / consenting friend)
4. Week 2 (19–25 Dec): Zero-shot voice cloning MVP on Google Colab (T4 GPU)

## Blockers / Open Questions
- Need to confirm whether local laptop has a working microphone for recording voice samples
