import numpy as np, soundfile as sf, onnxruntime as ort
OUT="/tmp/assets"

def yin_f0(x, sr=16000, hop=160, win=1024, fmin=65.0, fmax=1200.0, thr=0.15):
    # Mirrors the Kotlin port: YIN with CMND + abs threshold + parabolic interp
    tau_min=max(2,int(sr/fmax)); tau_max=min(win//2,int(sr/fmin))
    n=len(x); nframes=1+max(0,(n-win)//hop)
    out=np.zeros(nframes,np.float32)
    for i in range(nframes):
        fr=x[i*hop:i*hop+win]
        if len(fr)<win: fr=np.pad(fr,(0,win-len(fr)))
        # difference function
        d=np.zeros(tau_max+1)
        for tau in range(1,tau_max+1):
            diff=fr[:win-tau]-fr[tau:win-0][:win-tau]
            d[tau]=np.dot(diff,diff)
        # cumulative mean normalized difference
        cmnd=np.ones(tau_max+1); run=0.0
        for tau in range(1,tau_max+1):
            run+=d[tau]; cmnd[tau]=d[tau]*tau/run if run>0 else 1.0
        # absolute threshold
        tau=-1
        t=tau_min
        while t<tau_max:
            if cmnd[t]<thr:
                while t+1<tau_max and cmnd[t+1]<cmnd[t]: t+=1
                tau=t; break
            t+=1
        if tau==-1:
            # fallback: global min in range
            tau=tau_min+int(np.argmin(cmnd[tau_min:tau_max]))
            if cmnd[tau]>0.6: out[i]=0.0; continue
        # parabolic interpolation
        if 1<tau<tau_max-1:
            a,b,c=cmnd[tau-1],cmnd[tau],cmnd[tau+1]
            denom=(a+c-2*b)
            shift=0.5*(a-c)/denom if denom!=0 else 0.0
            tau=tau+shift
        out[i]=sr/tau if tau>0 else 0.0
    return out

for src,name in [("base.wav","piper"),("mms_base.wav","mms")]:
    wav,sr=sf.read(f"{OUT}/{src}"); wav=wav.astype(np.float32)
    import librosa
    w16=librosa.resample(wav,orig_sr=sr,target_sr=16000) if sr!=16000 else wav
    f0y=yin_f0(w16)
    fp,_,_=librosa.pyin(w16,sr=16000,fmin=65,fmax=1200,frame_length=1024,hop_length=160,fill_na=0.0)
    mlen=min(len(f0y),len(fp)); a=f0y[:mlen]; b=fp[:mlen]
    voiced=(b>50)
    err=np.abs(a[voiced]-b[voiced])
    print(f"{name}: frames={mlen} yin_voiced%={100*np.mean(a>50):.0f} pyin_voiced%={100*np.mean(b>50):.0f} medianAbsErr(voiced)={np.median(err):.1f}Hz meanYIN={np.mean(a[a>50]):.0f}")
    # synth with YIN f0 to confirm audio
    vec=ort.InferenceSession(f"{OUT}/vec-768-layer-12.onnx",providers=["CPUExecutionProvider"])
    netg=ort.InferenceSession(f"{OUT}/gura_talk_v2.onnx",providers=["CPUExecutionProvider"])
    embed=vec.run(None,{"source":w16[None,None,:]})[0]; feats=np.repeat(embed,2,axis=1).astype(np.float32); L=feats.shape[1]
    pf=np.interp(np.linspace(0,1,L),np.linspace(0,1,len(f0y)),f0y).astype(np.float32)*2**(7/12)
    lo=1127*np.log(1+50/700); hi=1127*np.log(1+1100/700)
    m=1127*np.log(1+pf/700); m[m>0]=(m[m>0]-lo)*254/(hi-lo)+1; m[m<=1]=1; m[m>255]=255
    pc=np.rint(m).astype(np.int64).reshape(1,L)
    o=netg.run(None,{"phone":feats,"phone_lengths":np.array([L],np.int64),"pitch":pc,"pitchf":pf.reshape(1,L),
        "ds":np.array([0],np.int64),"rnd":np.random.randn(1,192,L).astype(np.float32)})[0].squeeze()
    sf.write(f"{OUT}/{name}_yin_gura7.wav",np.clip(o,-1,1),40000)

# Build A/B engine comparison: piper(sherpa-quality) vs mms, both YIN+gura+7
import librosa
sil=np.zeros(int(40000*0.5),np.float32)
p=sf.read(f"{OUT}/piper_yin_gura7.wav")[0].astype(np.float32)
mwav=sf.read(f"{OUT}/mms_yin_gura7.wav")[0].astype(np.float32)
sf.write(f"{OUT}/AB_engines_piper_then_mms.wav",np.concatenate([p,sil,mwav]),40000)
print("wrote AB_engines + *_yin_gura7.wav")
