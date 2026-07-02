"""Regenerates app/src/test/resources/golden_logmel.json from rvc_lib.log_mel."""
import numpy as np, json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from rvc_lib import log_mel
i = np.arange(4000)
x = (np.sin(2*np.pi*220*i/16000) + 0.3*np.sin(2*np.pi*1000*i/16000)).astype(np.float32)
m = log_mel(x)
sel = [{"mel": mb, "frame": fr, "value": float(m[mb, fr])}
       for mb in [0, 20, 40, 64, 100, 127] for fr in [0, 5, 12, 25]]
out = os.path.join(os.path.dirname(__file__), "..", "app/src/test/resources/golden_logmel.json")
json.dump({"n": 4000, "frames": int(m.shape[1]), "points": sel}, open(out, "w"), indent=1)
print("written", out)
