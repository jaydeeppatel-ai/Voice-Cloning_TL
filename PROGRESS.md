# Project Progress — Voice Cloning & Speech Synthesis Studio

- **Current Week:** Week 1 Complete (wrapping up 22 Dec) → Ready for Week 2 (Zero-shot Voice Cloning MVP on Colab GPU)
- **Target Deadline:** 10 January (buffer: 9–10 January; target finish: 8 January)
- **Last Commit Date:** 2026-12-22 (Week 1 Step 3 finalized on `jaydeeppatel-ai-week1-mel`; PR #77 merged into `upstream/jaydeeppatel-ai` as `d23637d`)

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
- Completed Week 1, Step 3 (2026-12-21/22 — Mel-Spectrograms & Two-Voice Comparison):
  - Verified laptop microphone and added `samples/my_voice.wav` (`48,000 Hz`, stereo, `16-bit PCM`, `4.75 s`, `892 KB`, peak `0.6006`, RMS `0.0824`), speaking the exact same sentence as `samples/arctic_a0001.wav`
  - Implemented `src/mel_demo.py` (`load_and_resample`, `compute_mel_db`, `plot_mel_spectrogram`, `plot_voice_comparison`, `main`) and `tests/test_mel_demo.py` (7 tests)
  - Ran `.venv/bin/python -m src.mel_demo` to generate `outputs/mel_arctic.png` (`(80, 243)`) and `outputs/mel_comparison.png` (`(80, 298)`, shared `0–8,000 Hz` Mel axis and `-80` to `0 dB` scale)
  - Ran full test suite: **19/19 tests passing** (`unittest`)
  - Updated `README.md`, `PROGRESS.md`, and `NOTES.md` to close out Week 1

## In Progress
- Push `jaydeeppatel-ai-week1-mel` and open PR targeting `jaydeeppatel-ai` (do not target `main`)
- Optional before Week 2 kickoff: quick 2-minute Week 1 demo rehearsal using `outputs/waveform.png`, `outputs/stft_linear*.png`, `outputs/mel_arctic.png`, and `outputs/mel_comparison.png`

## Next
1. Push `jaydeeppatel-ai-week1-mel`, open & merge PR against `jaydeeppatel-ai`
2. Week 2: Zero-shot voice cloning MVP on Google Colab (T4 GPU)
3. Week 3: Gradio studio UI (`noisereduce` + side-by-side spectrogram comparison)
4. Week 4 (by 8 Jan): Responsible AI watermark/notice, polish, tests, docs, and 2-minute demo video

## Blockers / Open Questions
- None — Week 1 audio samples, DSP scripts, unit tests, and documentation are complete.
