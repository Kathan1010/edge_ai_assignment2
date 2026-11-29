"""
Mission 3 -- features on the board.  Team 19 (ByteCrew).

    python mission3/mission3_board.py plot                          # log-mel of one clip per class
    python mission3/mission3_board.py --port COM9 --tag starter_COM run10    # 10 s at speed=1, features on
    python mission3/mission3_board.py --port COM9 --tag fast_COM speeds      # fastest speed, feat off / on
    python mission3/mission3_board.py --port COM9 --tag fast_COM variants    # 25/10 ms windows, 13 MFCCs

Format everywhere: 16 kHz, anti-alias on, int16, S = 0.75 (our Mission 2 choice).
Board features are compared with NumPy run on the SAME quantised samples.
Results are added to mission3/results.json under the given --tag.
"""
import argparse
import json
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE, os.path.join(ROOT, "mission2")]
from board_link import Board                                   # noqa: E402
from team_audio import CLASSES, clip_list, get_clip            # noqa: E402
from quant import quantise, pack                               # noqa: E402
from features_np import features, board_input                  # noqa: E402

TEAM, FS, FMT, S = 19, 16000, "i16", 0.75
RES = os.path.join(HERE, "results.json")
CLIPS = clip_list(TEAM)


def save_result(tag, key, val):
    d = json.load(open(RES)) if os.path.exists(RES) else {}
    d.setdefault(tag, {})[key] = val
    json.dump(d, open(RES, "w"), indent=1)


def stream_audio(ids):
    """Concatenate clips (one of each class, repeated) -> quantised codes."""
    x = np.concatenate([get_clip(TEAM, c, fs=FS, antialias=True) for c in ids])
    return quantise(x, FMT, S)


def mixed_ids(n):
    """n clips cycling through the classes: on, off, stop, go, unknown, silence, on, ..."""
    by = {lab: [c for c, l in CLIPS if l == lab] for lab in CLASSES}
    return [by[CLASSES[i % 6]][i // 6] for i in range(n)]


def open_board(port):
    b = Board(port, timeout=5.0)
    b.ser.write(b"\n"); time.sleep(0.05); b.ser.reset_input_buffer()
    return b


def run_and_compare(b, q, speed, win=480, hop=320, nfft=512, mels=40, mfcc=0, feat=True):
    payload = pack(q, FMT)
    t = time.time()
    r = b.stream(payload, fs=FS, fmt=FMT, scale=S, win=win, hop=hop, nfft=nfft, mels=mels, mfcc=mfcc,
                 feat=feat, store="none", speed=speed, samples_per_packet=320)
    wall = time.time() - t
    bd = r["board"] or {}
    out = dict(speed=speed, win=win, hop=hop, nfft=nfft, mels=mels, mfcc=mfcc, feat=feat,
               audio_s=r["audio_seconds"], wall_s=wall, board=bd,
               expected=r["expected_features"], received=int(len(r["features"])), lost=r["lost_features"],
               lost_samples=int(len(q) - bd.get("samples", 0)), bad_crc_back=r["bad_crc_back"])
    if feat and len(r["features"]):
        us = r["compute_us"]
        out.update(compute_us_mean=float(us.mean()), compute_us_max=float(us.max()), compute_us_min=float(us.min()),
                   budget_us=hop / FS * 1e6)
        if len(r["lag_s"]):
            out.update(lag_first=float(r["lag_s"][0]), lag_last=float(r["lag_s"][-1]),
                       lag_max=float(r["lag_s"].max()), lag_median=float(np.median(r["lag_s"])))
        # NumPy on the SAME quantised samples, aligned by first_sample
        F, first = features(board_input(q, FMT, S), FS, win, hop, nfft, mels, mfcc, return_first=True)
        pos = {int(f): i for i, f in enumerate(first)}
        idx = [pos.get(int(f), -1) for f in r["first_sample"]]
        ok = [i for i, j in enumerate(idx) if j >= 0]
        diff = np.abs(r["features"][ok] - F[[idx[i] for i in ok]])
        out.update(compared=len(ok), max_abs_diff_db=float(diff.max()), mean_abs_diff_db=float(diff.mean()),
                   frac_over_005=float((diff > 0.05).mean()))
        # bytes sent back per second: 9 header + 8 + 4*dim + 4 crc per frame
        dim = mfcc or mels
        out["bytes_back_per_frame"] = 9 + 8 + 4 * dim + 4
        out["bytes_back_per_s"] = out["bytes_back_per_frame"] * FS / hop
    return out


def show(o):
    s = f"  speed={o['speed']:<4} feat={int(o['feat'])} win={o['win']} hop={o['hop']} out={o['mfcc'] or o['mels']}: "
    s += f"lost samples {o['lost_samples']}, features {o['received']}/{o['expected']}"
    if "compute_us_mean" in o:
        s += f", compute {o['compute_us_mean']:.0f} us (max {o['compute_us_max']:.0f}) of {o['budget_us']:.0f} us budget"
    if "lag_last" in o:
        s += f", lag first {o['lag_first']*1000:.0f} ms -> last {o['lag_last']*1000:.0f} ms"
    if "max_abs_diff_db" in o:
        s += f", max |board-numpy| {o['max_abs_diff_db']:.4f} dB"
    s += f", wall {o['wall_s']:.1f} s for {o['audio_s']:.0f} s"
    print(s, flush=True)


# ------------------------------------------------------------------ commands
def cmd_plot():
    by = {lab: [c for c, l in CLIPS if l == lab][0] for lab in CLASSES}
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True)
    vmin, vmax = -75, 5
    for ax, lab in zip(axs.flat, CLASSES):
        F = features(get_clip(TEAM, by[lab], fs=FS, antialias=True), FS)
        im = ax.imshow(F.T, origin="lower", aspect="auto", cmap="Blues_r" if False else "viridis",
                       vmin=vmin, vmax=vmax, extent=[0, F.shape[0] * 20, 0, 40])
        ax.set_title(f"{lab}  (clip {by[lab]})", fontsize=10, loc="left")
    for ax in axs[-1]:
        ax.set_xlabel("time (ms)")
    for ax in axs[:, 0]:
        ax.set_ylabel("mel band")
    cb = fig.colorbar(im, ax=axs, shrink=0.85)
    cb.set_label("log-mel energy (dB)")
    fig.suptitle("Team 19 log-mel features (16 kHz, win 30 ms, hop 20 ms, 40 mels), NumPy", x=0.02, ha="left", fontsize=11)
    fig.savefig(os.path.join(HERE, "fig7_logmel_per_class.png"), dpi=150, bbox_inches="tight")
    print("wrote fig7_logmel_per_class.png")


def cmd_run10(b, tag):
    q = stream_audio(mixed_ids(10))
    o = run_and_compare(b, q, speed=1.0)
    show(o)
    save_result(tag, "run10", o)


def cmd_speeds(b, tag):
    q = stream_audio(mixed_ids(6))
    res = {"feat_off": [], "feat_on": []}
    for feat in (False, True):
        for speed in (1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 30, 40, 60):
            o = run_and_compare(b, q, speed=speed, feat=feat)
            o["zero_loss"] = (o["lost_samples"] == 0 and o["board"].get("seq_gaps", 1) == 0
                              and o["board"].get("bad_crc", 1) == 0 and (not feat or o["lost"] == 0))
            show(o)
            res["feat_on" if feat else "feat_off"].append(o)
            if not o["zero_loss"]:
                break
    save_result(tag, "speeds", res)


def cmd_variants(b, tag):
    q = stream_audio(mixed_ids(10))
    res = []
    for win, hop, mfcc in ((480, 320, 0), (480, 320, 13), (400, 160, 0), (400, 160, 13)):
        o = run_and_compare(b, q, speed=1.0, win=win, hop=hop, mfcc=mfcc)
        show(o)
        res.append(o)
    save_result(tag, "variants", res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["plot", "run10", "speeds", "variants"])
    ap.add_argument("--port")
    ap.add_argument("--tag", default="test")
    a = ap.parse_args()
    if a.what == "plot":
        cmd_plot()
    else:
        b = open_board(a.port)
        {"run10": cmd_run10, "speeds": cmd_speeds, "variants": cmd_variants}[a.what](b, a.tag)
        b.close()
