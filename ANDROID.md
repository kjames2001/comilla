# Comilla for Android

Silent dictation by lip reading — the Android port of
[Comilla](https://github.com/IgnacioNavarro/comilla) by Ignacio Navarro
(MIT, macOS original). Point the camera at your face, mouth a sentence
(microphone off), and the recognised text is inserted into whatever app
has focus.

Code in this fork is provided under the same MIT terms as the upstream
project. **Model weights are not redistributed here** and carry their own
licences (see below).

## What it does

- Live lip-reading: mouth crops are tracked with Google MediaPipe Face
  Landmarker, run through an ONNX visual speech model, decoded with CTC.
- Floating pill shows the live draft; a pause commits the phrase and it
  is inserted into the focused text field of any app (accessibility
  service + overlay permission).
- English and Chinese models, switchable in-app; each language keeps its
  own model file.
- No microphone permission, no network permission, nothing recorded or
  stored.

## v0.2.0

- Camera button opens a picker listing every lens (wide, ultrawide,
  tele, periscope, front) with 35 mm-equivalent focal labels.
- Zoom slider under the status line (works while dictating).
- The floating pill's "Cam" button cycles through all lenses.
- Lens choice and zoom survive restarts; if a lens disappears the app
  falls back to the default camera.

## Build

Requirements: JDK 17+, Android SDK with compileSdk 35 (AGP 8.6+).

```sh
cd android
./gradlew assembleDebug        # APK: app/build/outputs/apk/debug/app-debug.apk
./gradlew test                 # JVM parity tests (MouthTracker/Recording/Vocab
                               # vs the Python reference, both languages)
```

minSdk 26, targetSdk 34. Debug-signed; arm64 primary.

## Models

The APK ships no weights. Two routes:

1. **Use pre-exported ONNX** (what the delivered build used):
   `adb push vsr_en.onnx /sdcard/Android/data/com.jarvis.comilla/files/models/`
   (same for `vsr_zh.onnx`), or pick the file in-app via Model.
2. **Export yourself** from the upstream checkpoints, on any machine with
   Python 3.11+:

```sh
./setup_export_env.sh          # venv + torch/onnxruntime deps
./fetch_model.sh               # Auto-AVSR visual encoder (English) weights
# then export/export_zh.py / export/quantize.py etc. — see script docstrings
```

`export/` contains the full pipeline: ONNX export, int8 MatMul quantisation,
and the validation harnesses (`e2e_test.py`, `dump_parity.py`,
`zh_model_test.py`, plus the decoding experiments `beam_test.py` and
`lm_rescore.py`). Test fixtures (research dataset clips) are not included
in this repo; the harnesses accept clip paths and reference transcripts.

### Model credits and licences

- English: Auto-AVSR visual encoder —
  [nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base](https://huggingface.co/nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base)
  (code Apache-2.0, mpc001/auto_avsr).
- Chinese: CNVSRC2025 baseline —
  [ReflectionL/CNVSRC2025Baseline](https://huggingface.co/ReflectionL/CNVSRC2025Baseline)
  (non-commercial research licence).
- Face landmarks: Google MediaPipe Face Landmarker (bundled task file).
- Inference: ONNX Runtime Mobile 1.32.

Weights are for research / private study; check each upstream's terms.

## Measured performance

- English (multivsr clip, full face, live path): exact transcription of
  "So this is part of the paradise papers that came out this weekend".
- Chinese (Chinese-LiPS, unseen dataset): 50–81% CER full-face, ~60% CER
  on mouth crops. Usable for short phrases at best — treat as beta.
- Kotlin MouthTracker / Recording / Vocab verified identical to the
  Python reference on real frames (JVM unit tests, both languages).

## Decoding notes (negative results, for the record)

Greedy CTC decoding is used because nothing else helped:

- **Beam search** (widths 4–32): 0 divergences from greedy across 147
  decoding windows (EN + ZH); on the few windows where it differed, it
  inserted spurious tokens. Without a language model the beam maximises
  the same posterior mode greedy already finds.
- **N-gram LM rescoring** (20-best, wiki-trained char trigram, λ sweep):
  ≤0.7 pt CER on one fixture set with per-clip regressions; the correct
  transcripts are absent from the candidate set because the visual model
  is confidently wrong. Rescoring cannot fix that; only a generative LM
  over the visual features (cf. VALLR) can, and that is far beyond
  on-device budget.

The accuracy ceiling is the visual model, not the decoder.
