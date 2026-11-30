"""
host_compare.py -- check our features.h (doorbell_board_starter/) against NumPy (and the starter) ON THE LAPTOP,
before flashing the board.  Team 19, Mission 3.
    g++ -O2 -o mission3/host_test.exe mission3/host_test.cpp
    python mission3/host_compare.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE, os.path.join(ROOT, "mission2")]
from team_audio import clip_list, get_clip      # noqa: E402
from quant import quantise                      # noqa: E402
from features_np import features, board_input   # noqa: E402

EXE = os.path.join(HERE, "host_test.exe")
ids = [c for c, _ in clip_list(19)][::12]       # 12 clips spread over all classes
x = board_input(quantise(np.concatenate([get_clip(19, c, fs=16000, antialias=True) for c in ids]), "i16", 0.75), "i16", 0.75)
tmp = tempfile.mkdtemp()
fin = os.path.join(tmp, "x.f32")
x.astype("<f4").tofile(fin)

configs = [(480, 320, 512, 40, 0), (480, 320, 512, 40, 13), (400, 160, 512, 40, 0), (400, 160, 512, 40, 13)]
for win, hop, nfft, mels, mfcc in configs:
    ref = features(x, 16000, win, hop, nfft, mels, mfcc)
    dim = mfcc or mels
    for kind in (["starter", "fast"] if (win, hop, mfcc) == (480, 320, 0) else ["fast"]):
        fout = os.path.join(tmp, f"{kind}.f32")
        r = subprocess.run([EXE, kind, fin, fout, "16000", str(win), str(hop), str(nfft), str(mels), str(mfcc)],
                           capture_output=True, text=True)
        F = np.fromfile(fout, "<f4").reshape(-1, dim)
        d = np.abs(F - ref)
        print(f"win={win} hop={hop} out={dim:2d} {kind:7s}: {r.stdout.strip():40s} max |diff| {d.max():.5f} dB, "
              f"mean {d.mean():.6f} dB, frames {len(F)} vs {len(ref)}")
