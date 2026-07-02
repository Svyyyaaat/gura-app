# Gura TTS — text → Gawr Gura voice (Android)

Type or paste text, tap **Speak**, and hear it read back in Gawr Gura's voice.
Built and tested to target a **Google Pixel 7 Pro** (arm64, Android 13+).
Free, no API keys, no meaningful rate limits.

## The pipeline

TTS → RVC voice conversion (the approach the VTuber-cover community actually
uses for Gura). The base speech comes from **Microsoft Edge TTS** (the free
neural voices used by the `edge-tts` ecosystem — far better prosody than any
on-device open TTS); the voice conversion runs **entirely on the phone** in
ONNX Runtime:

```
text
 └─▶ Edge TTS (network, free)          → natural 24 kHz speech → 16 kHz
      ├─▶ ContentVec vec-768-l12       → content features [1,T,768]
      ├─▶ RMVPE (ONNX)                 → F0, median-filtered, transposable
      └─▶ Gura RVC net_g (ONNX)        → 40 kHz audio in Gura's voice
```

Key correctness details (all validated against RVC's canonical PyTorch
implementation and covered by host unit tests in `app/src/test`):

- **RMVPE** pitch, not a hand-rolled tracker. Its log-mel front-end uses the
  **HTK mel scale** (`librosa.filters.mel(..., htk=True)`) — with the default
  Slaney scale every pitch decodes ~28% flat. The exact filterbank ships as an
  asset and the Kotlin STFT/mel is tested against Python golden vectors.
- Excitation noise scaled by **0.66666** per `models.py` — the widely-copied
  community ONNX inference script feeds full-scale noise (1.5× intended),
  which audibly rasps.
- F0 median filter (kernel 3) per `pipeline.py`.
- 0.3 s reflect padding around each chunk, trimmed after synthesis, to kill
  chunk-boundary artifacts.

## In-app controls

- **Base voice**: en-US-AnaNeural (default; a child voice whose ~300 Hz
  register already sits where Gura speaks), Jenny, Ava, Aria, Michelle.
- **Gura model**: GuraTalkV2 or GuraWhisperV4 (660 epochs) — both bundled.
- **Pitch**: −12…+12 semitones, default 0 (Ana needs no transpose; try +4
  with the lower adult voices).

## Models

| Model | Size | Delivery |
|-------|------|----------|
| GuraTalkV2 + GuraWhisperV4 (RVC net_g) | 110 MB each | **Bundled** in the APK as split parts, assembled on first launch |
| ContentVec `vec-768-layer-12` | 377 MB | Downloaded once (HuggingFace) |
| RMVPE pitch model | 362 MB | Downloaded once (HuggingFace) |

First launch downloads ≈740 MB over Wi-Fi. After that, only the TTS request
itself touches the network (a few KB of SSML + compressed audio per line).

## Build

```bash
# Android SDK with platform-34 + build-tools 34, JDK 17+
./gradlew :app:testDebugUnitTest   # DSP golden tests
./gradlew :app:assembleDebug
# -> app/build/outputs/apk/debug/app-debug.apk (~245 MB)
```

`tools/` contains the Python reference pipeline (`rvc_lib.py` mirror of the
Kotlin DSP), the ONNX export script for the Gura checkpoints, and the golden
test-vector generator.

## Install

```bash
adb install -r app-debug.apk
```
or copy the APK to the phone and open it (allow "install unknown apps").

## Notes / attribution

- Gura voice models are community-trained RVC models (`dacoolkid44/VTuber-RVC`
  GuraTalkV2; `NKS/GawrGura_RVC_V2_WhisperExtraV4`). Fan project — **not
  affiliated with or endorsed by** Gawr Gura, hololive, or COVER Corp. Personal,
  non-commercial use; respect the talent's and COVER's guidelines.
- Base speech: Microsoft Edge read-aloud voices (free consumer endpoint).
- Voice encoder: ContentVec. Pitch: RMVPE. Conversion graph: RVC-Project.
