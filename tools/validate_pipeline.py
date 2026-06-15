import numpy as np, soundfile as sf, librosa, onnxruntime as ort
import sherpa_onnx, os

OUT="/tmp/assets"
MODEL_SR=40000

# 1) Generate a TTS base clip with the exact model we will ship
cfg = sherpa_onnx.OfflineTtsConfig(
    model=sherpa_onnx.OfflineTtsModelConfig(
        vits=sherpa_onnx.OfflineTtsVitsModelConfig(
            model=f"{OUT}/vits-piper-en_US-hfc_female-medium/en_US-hfc_female-medium.onnx",
            tokens=f"{OUT}/vits-piper-en_US-hfc_female-medium/tokens.txt",
            data_dir=f"{OUT}/vits-piper-en_US-hfc_female-medium/espeak-ng-data",
        ), num_threads=2),
    max_num_sentences=2)
tts = sherpa_onnx.OfflineTts(cfg)
text = "Hey chat, it's me, Gura! Welcome back to the stream. A is for shark, obviously."
audio = tts.generate(text, sid=0, speed=1.0)
base = np.array(audio.samples, dtype=np.float32); base_sr = audio.sample_rate
sf.write(f"{OUT}/base.wav", base, base_sr)
print("TTS base:", base.shape, base_sr, "dur", len(base)/base_sr)

# 2) ContentVec features from 16k audio
vec = ort.InferenceSession(f"{OUT}/vec-768-layer-12.onnx", providers=["CPUExecutionProvider"])
netg= ort.InferenceSession(f"{OUT}/gura_talk_v2.onnx", providers=["CPUExecutionProvider"])

wav16k = librosa.resample(base, orig_sr=base_sr, target_sr=16000)
feats_in = wav16k[None,None,:].astype(np.float32)
embed = vec.run(None, {"source": feats_in})[0]          # [1,T,768]
feats = np.repeat(embed, 2, axis=1).astype(np.float32)  # [1,2T,768]
L = feats.shape[1]
print("contentvec embed:", embed.shape, "-> feats:", feats.shape)

# 3) F0 via pyin (YIN-family) at 10ms hop (100 fps) to match feats length
f0, vflag, vprob = librosa.pyin(wav16k, sr=16000, fmin=65, fmax=1200,
                                frame_length=1024, hop_length=160, fill_na=0.0)
# resample f0 to exactly L frames
x_old = np.linspace(0,1,len(f0)); x_new=np.linspace(0,1,L)
pitchf = np.interp(x_new, x_old, np.nan_to_num(f0)).astype(np.float32)

F0_UP_KEY = 12  # Gura is high-pitched: shift up 12 semitones
pitchf = pitchf * 2**(F0_UP_KEY/12)

# coarse pitch (RVC standard mel mapping)
f0_min,f0_max=50,1100
mel_min=1127*np.log(1+f0_min/700); mel_max=1127*np.log(1+f0_max/700)
f0_mel=1127*np.log(1+pitchf/700)
f0_mel[f0_mel>0]=(f0_mel[f0_mel>0]-mel_min)*254/(mel_max-mel_min)+1
f0_mel[f0_mel<=1]=1; f0_mel[f0_mel>255]=255
pitch=np.rint(f0_mel).astype(np.int64)

phone=feats
plen=np.array([L],dtype=np.int64)
pitch=pitch.reshape(1,L); pitchf=pitchf.reshape(1,L).astype(np.float32)
ds=np.array([0],dtype=np.int64)
rnd=np.random.randn(1,192,L).astype(np.float32)
out=netg.run(None,{"phone":phone,"phone_lengths":plen,"pitch":pitch,
                   "pitchf":pitchf,"ds":ds,"rnd":rnd})[0]
out=out.squeeze()
print("net_g out:", out.shape, "min/max", float(out.min()), float(out.max()),
      "rms", float(np.sqrt((out**2).mean())))
sf.write(f"{OUT}/gura_out.wav", np.clip(out,-1,1), MODEL_SR)
print("WROTE", f"{OUT}/gura_out.wav", "dur", len(out)/MODEL_SR)
