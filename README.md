# Gura TTS — on-device text → Gawr Gura voice (Android)

Type or paste text, tap **Speak**, and hear it read back in Gawr Gura's voice.
Everything runs **on the phone** after a one-time model download — no server, no
account, no API keys, and no rate limits. Built and tested to target a **Google
Pixel 7 Pro** (arm64, Android 13+).

## The pipeline

This uses the community-standard **TTS → RVC voice-conversion** approach, which
gives a far more faithful "Gura" timbre than any direct character-TTS model.
All stages are ONNX and run in a single [ONNX Runtime](https://onnxruntime.ai/)
session stack (no native-library conflicts):

```
text
 └─▶ MMS-English VITS (ONNX)        → clean 16 kHz neutral speech
      └─▶ ContentVec vec-768-l12    → content/phonetic features  [1,T,768]
      └─▶ YIN pitch tracker (Kotlin)→ F0 per frame, transposed by the pitch slider
           └─▶ Gura RVC net_g (ONNX)→ 40 kHz audio in Gawr Gura's voice
```

Why these choices:

- **MMS-English** front-end takes raw characters (no espeak phonemizer), so the
  whole app is one clean `onnxruntime-android` dependency and produces 16 kHz
  audio that feeds ContentVec/YIN with **zero resampling**.
- **RVC** (Retrieval-based Voice Conversion) is what the VTuber-cover community
  uses for Gura; high-quality models are freely available. We use the
  speech-optimized **GuraTalkV2** model.
- **YIN** in Kotlin replaces RVC's pyworld/RMVPE F0 so there's no extra 360 MB
  model and no DSP-heavy mel pipeline on device. It was validated against
  `librosa.pyin` (median error a few Hz on voiced frames).
- A **pitch slider** (−12…+12 semitones, default **+7**) tunes Gura's register.

## Models & first-run download

| Model | Size | Where it comes from |
|-------|------|---------------------|
| Gura RVC `net_g` (GuraTalkV2) | 110 MB | **Bundled** in the APK as split parts, concatenated on first launch |
| MMS-English VITS | 114 MB | Downloaded once from HuggingFace (`Xenova/mms-tts-eng`) |
| ContentVec `vec-768-layer-12` | 377 MB | Downloaded once from HuggingFace (`DogManTC/test-rvc-onnx`) |

First launch downloads ≈490 MB once over Wi-Fi, then the app is fully offline
and unlimited. The Pixel 7 Pro's 12 GB RAM comfortably holds all three sessions.

## Build

```bash
# Android SDK with platform-34 + build-tools 34, JDK 17+
./gradlew :app:assembleDebug
# -> app/build/outputs/apk/debug/app-debug.apk  (~134 MB)
```

`tools/prepare_assets.sh` verifies the committed model parts reassemble to the
expected SHA-256. `tools/export_gura_onnx.py` documents how the Gura `.pth` was
exported to ONNX, and `tools/validate_pipeline.py` / `tools/yin_reference.py`
are the Python references the Kotlin port mirrors.

## Install

```bash
adb install -r app-debug.apk
```
or copy the APK to the phone and open it (allow "install unknown apps").

## Notes / attribution

- The Gura voice model is a community-trained RVC model
  (`dacoolkid44/VTuber-RVC`, GuraTalkV2). This is a fan project and is **not
  affiliated with or endorsed by** Gawr Gura, hololive, or COVER Corp. Use it
  for personal, non-commercial purposes and respect the talent's and COVER's
  guidelines.
- TTS front-end: Meta's MMS-TTS (CC-BY-NC), ONNX export by Xenova.
- Voice encoder: ContentVec; conversion graph: RVC-Project.
