"""Corrected RVC pipeline reference. The mel/STFT/decode math here mirrors the
Kotlin port 1:1 (reflect pad, periodic hann, magnitude STFT, librosa-slaney mel
matrix loaded from the same binary asset the app ships)."""
import numpy as np, onnxruntime as ort, librosa
from scipy import signal as sps

ASSETS = "/tmp/assets"

# ---------------- mel (mirrors Kotlin) ----------------
N_FFT, HOP, N_MELS = 1024, 160, 128
_mel_basis = librosa.filters.mel(sr=16000, n_fft=N_FFT, n_mels=N_MELS, fmin=30, fmax=8000, htk=True)  # HTK per RVC rmvpe.py, [128,513]
_hann = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(N_FFT) / N_FFT))  # periodic

def save_mel_basis(path):
    _mel_basis.astype("<f4").tofile(path)

def log_mel(x16k):
    pad = N_FFT // 2
    xp = np.concatenate([x16k[1:pad+1][::-1], x16k, x16k[-pad-1:-1][::-1]])
    n_frames = 1 + len(x16k) // HOP
    mag = np.empty((N_FFT // 2 + 1, n_frames), np.float32)
    for t in range(n_frames):
        fr = xp[t*HOP : t*HOP + N_FFT] * _hann
        sp = np.fft.rfft(fr)
        mag[:, t] = np.abs(sp)
    mel = _mel_basis @ mag
    return np.log(np.clip(mel, 1e-5, None)).astype(np.float32)  # [128,T]

# ---------------- RMVPE ----------------
_cents = np.pad(20.0 * np.arange(360) + 1997.3794084376191, (4, 4))

class Rmvpe:
    def __init__(self, path=f"{ASSETS}/rmvpe.onnx"):
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    def f0(self, x16k, thred=0.03):
        mel = log_mel(x16k)
        T = mel.shape[1]
        n_pad = 32 * ((T - 1) // 32 + 1) - T
        if n_pad > 0:
            mel = np.pad(mel, ((0, 0), (0, n_pad)))
        hidden = self.sess.run(None, {"input": mel[None]})[0][0][:T]  # [T,360]
        sal = np.pad(hidden, ((0, 0), (4, 4)))
        center = np.argmax(hidden, axis=1) + 4
        f0 = np.zeros(T, np.float32)
        for t in range(T):
            s = sal[t, center[t]-4 : center[t]+5]
            c = _cents[center[t]-4 : center[t]+5]
            cents = (s * c).sum() / s.sum()
            if hidden[t].max() > thred:
                f0[t] = 10.0 * 2.0 ** (cents / 1200.0)
        return f0  # 100 fps

# ---------------- conversion ----------------
class Converter:
    PAD16 = 4800  # 0.3 s reflect padding against edge artifacts
    def __init__(self, netg_path, vec_path=f"{ASSETS}/vec-768-layer-12.onnx"):
        self.vec = ort.InferenceSession(vec_path, providers=["CPUExecutionProvider"])
        self.net = ort.InferenceSession(netg_path, providers=["CPUExecutionProvider"])
        self.rmvpe = Rmvpe()

    def convert(self, wav16k, transpose=0, noise_scale=0.66666, medfilt=True, seed=None):
        P = self.PAD16
        x = np.concatenate([wav16k[1:P+1][::-1], wav16k, wav16k[-P-1:-1][::-1]]).astype(np.float32)
        embed = self.vec.run(None, {"source": x[None, None]})[0]        # [1,T,768]
        feats = np.repeat(embed, 2, axis=1).astype(np.float32)
        L = feats.shape[1]
        f0 = self.rmvpe.f0(x)
        if medfilt:
            f0 = sps.medfilt(f0, 3)
        pf = np.interp(np.linspace(0, 1, L), np.linspace(0, 1, len(f0)), f0).astype(np.float32)
        pf *= 2.0 ** (transpose / 12.0)
        lo = 1127 * np.log(1 + 50 / 700); hi = 1127 * np.log(1 + 1100 / 700)
        mel = 1127 * np.log(1 + pf / 700)
        mel[mel > 0] = (mel[mel > 0] - lo) * 254 / (hi - lo) + 1
        mel = np.clip(mel, 1, 255)
        pitch = np.rint(mel).astype(np.int64)
        rng = np.random.RandomState(seed) if seed is not None else np.random
        rnd = (rng.randn(1, 192, L) * noise_scale).astype(np.float32)
        out = self.net.run(None, {
            "phone": feats, "phone_lengths": np.array([L], np.int64),
            "pitch": pitch[None], "pitchf": pf[None],
            "ds": np.array([0], np.int64), "rnd": rnd})[0].squeeze()
        trim = int(round(P / len(x) * len(out)))
        out = out[trim:len(out)-trim]
        return np.clip(out, -1, 1)  # 40 kHz

def load16k(path):
    d, sr = librosa.load(path, sr=16000, mono=True)
    return d.astype(np.float32)
