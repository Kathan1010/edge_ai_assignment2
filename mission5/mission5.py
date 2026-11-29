"""
Mission 5 -- laptop vs board (domain shift).  Team 19 (ByteCrew).

    python mission5/mission5.py --port COM9 runs        # board features for the extra settings (all 144 clips)
    python mission5/mission5.py analyse                 # differences, heat maps, classifier -> results.json, figs

Settings (all 144 clips, streamed back to back in clip_list order, features computed ON THE BOARD):
  i16_S075_16k   16 kHz, filter on, int16, S = 0.75   (our choice; the Mission 4 full run)
  i8_S1_16k      16 kHz, filter on, int8,  S = 1
  i8_S05_16k     16 kHz, filter on, int8,  S = 0.5
  i8_S025_16k    16 kHz, filter on, int8,  S = 0.25
  i16_8k_nofilt   8 kHz, NO filter, int16, S = 0.75   (compared with 8 kHz laptop features of the FILTERED clips)
Frame settings keep 30 ms / 20 ms: 480/320/512 at 16 kHz, 240/160/256 at 8 kHz; 40 log-mels.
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
sys.path[:0] = [ROOT, os.path.join(ROOT, "mission2"), os.path.join(ROOT, "mission3")]
from board_link import Board                       # noqa: E402
from team_audio import CLASSES, clip_list, get_clip  # noqa: E402
from quant import quantise, pack                   # noqa: E402
from features_np import features, board_input      # noqa: E402

TEAM, MELS = 19, 40
CLIPS = clip_list(TEAM)
SETTINGS = {
    "i16_S075_16k": dict(fs=16000, fmt="i16", S=0.75, antialias=True),
    "i8_S1_16k": dict(fs=16000, fmt="i8", S=1.0, antialias=True),
    "i8_S05_16k": dict(fs=16000, fmt="i8", S=0.5, antialias=True),
    "i8_S025_16k": dict(fs=16000, fmt="i8", S=0.25, antialias=True),
    "i16_8k_nofilt": dict(fs=8000, fmt="i16", S=0.75, antialias=False),
}
LABEL = {"i16_S075_16k": "int16, S=0.75 (ours)", "i8_S1_16k": "int8, S=1", "i8_S05_16k": "int8, S=0.5",
         "i8_S025_16k": "int8, S=0.25", "i16_8k_nofilt": "8 kHz, no filter"}


def frame_cfg(fs):
    return (480, 320, 512) if fs == 16000 else (240, 160, 256)


def stream_x(fs, antialias):
    return np.concatenate([get_clip(TEAM, c, fs=fs, antialias=antialias) for c, _ in CLIPS])


# ------------------------------------------------------------------ board runs
def cmd_runs(port, speed, only):
    b = Board(port, timeout=5.0)
    b.ser.write(b"\n"); time.sleep(0.05); b.ser.reset_input_buffer()
    for name, s in SETTINGS.items():
        if only and name not in only:
            continue
        out = os.path.join(HERE, f"board_{name}.npz")
        if name == "i16_S075_16k" and not only:
            # reuse the Mission 4 full run (same setting, speed 1)
            d = np.load(os.path.join(ROOT, "mission4", "run_full.npz"))
            np.savez(out, features=d["features"], first_sample=d["first_sample"])
            print(name, "copied from mission4/run_full.npz")
            continue
        win, hop, nfft = frame_cfg(s["fs"])
        q = quantise(stream_x(s["fs"], s["antialias"]), s["fmt"], s["S"])
        t = time.time()
        r = b.stream(pack(q, s["fmt"]), fs=s["fs"], fmt=s["fmt"], scale=s["S"], win=win, hop=hop, nfft=nfft,
                     mels=MELS, feat=True, store="none", speed=speed, samples_per_packet=320)
        bd = r["board"] or {}
        np.savez(out, features=r["features"], first_sample=r["first_sample"])
        info = dict(setting=s, speed=speed, wall_s=time.time() - t, board=bd, expected=r["expected_features"],
                    received=len(r["features"]), lost_samples=len(q) - bd.get("samples", 0))
        json.dump(info, open(os.path.join(HERE, f"board_{name}.json"), "w"), indent=1)
        print(f"{name}: {info['received']}/{info['expected']} frames, lost samples {info['lost_samples']}, "
              f"gaps {bd.get('seq_gaps')}, bad_crc {bd.get('bad_crc')}, {info['wall_s']:.0f} s", flush=True)
    b.close()


# ------------------------------------------------------------------ analysis helpers
def frame_meta(first, fs, win):
    clip_len = fs
    start, end = first // clip_len, (first + win - 1) // clip_len
    return start, start != end


def clip_vectors(F, first, fs, win):
    """Per-clip vector: mean and std of each band over the clip's clean (non-straddling) frames."""
    cid, strad = frame_meta(first, fs, win)
    V = np.zeros((len(CLIPS), 2 * F.shape[1]))
    for k in range(len(CLIPS)):
        m = (cid == k) & ~strad
        V[k] = np.concatenate([F[m].mean(0), F[m].std(0)])
    return V


def split(seed=19):
    """Two thirds of each class for training, one third for testing, split BY CLIP (seeded)."""
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for lab in CLASSES:
        ids = np.array([c for c, l in CLIPS if l == lab])
        rng.shuffle(ids)
        tr += ids[:16].tolist(); te += ids[16:].tolist()
    return np.array(sorted(tr)), np.array(sorted(te))


def nearest_centroid(Vtr, ytr, Vte):
    mu, sd = Vtr.mean(0), Vtr.std(0) + 1e-9            # standardise with the TRAINING set only
    Z, Zt = (Vtr - mu) / sd, (Vte - mu) / sd
    cents = np.stack([Z[ytr == k].mean(0) for k in range(len(CLASSES))])
    d = ((Zt[:, None, :] - cents[None]) ** 2).sum(-1)
    return d.argmin(1)


def confusion(y, p):
    M = np.zeros((6, 6), int)
    for a, b_ in zip(y, p):
        M[a, b_] += 1
    return M


# ------------------------------------------------------------------ analysis
def cmd_analyse():
    y = np.array([CLASSES.index(l) for _, l in CLIPS])
    tr, te = split()
    R = {"split": dict(train=tr.tolist(), test=te.tolist(), train_per_class=16, test_per_class=8)}
    ref_cache = {}
    heat = {}
    for name, s in SETTINGS.items():
        fs, (win, hop, nfft) = s["fs"], frame_cfg(s["fs"])
        p = os.path.join(HERE, f"board_{name}.npz")
        if not os.path.exists(p):
            print("missing", p); continue
        d = np.load(p)
        Fb, first = d["features"].astype(np.float64), d["first_sample"].astype(np.int64)
        # laptop reference: ORIGINAL float32 clips, filter on (also for the 8 kHz no-filter run)
        if fs not in ref_cache:
            xr = stream_x(fs, True)
            Fl, f0 = features(xr, fs, win, hop, nfft, MELS, 0, return_first=True)
            ref_cache[fs] = (Fl, f0)
        Fl, f0 = ref_cache[fs]
        pos = {int(v): i for i, v in enumerate(f0)}
        idx = np.array([pos[int(v)] for v in first])
        Fl_m = Fl[idx]
        # same quantised samples (separates board arithmetic from data-path effects)
        q = quantise(stream_x(fs, s["antialias"]), s["fmt"], s["S"])
        Fq = features(board_input(q, s["fmt"], s["S"]), fs, win, hop, nfft, MELS, 0)[idx]
        # and the effect of the input alone (no quantisation): unfiltered float vs filtered float
        Fx = features(stream_x(fs, s["antialias"]), fs, win, hop, nfft, MELS, 0)[idx] if not s["antialias"] else Fl_m
        D = Fb - Fl_m
        A = np.abs(D)
        cid, strad = frame_meta(first, fs, win)
        cls = y[cid]
        per_band = A.mean(0)
        per_class = {CLASSES[k]: float(A[cls == k].mean()) for k in range(6)}
        hm = np.stack([A[cls == k].mean(0) for k in range(6)])
        heat[name] = hm
        res = dict(frames=len(first), mean_abs_db=float(A.mean()), worst_abs_db=float(A.max()),
                   median_abs_db=float(np.median(A)), mean_signed_db=float(D.mean()),
                   p99_abs_db=float(np.percentile(A, 99)),
                   per_band_mean_abs=per_band.tolist(), per_class_mean_abs=per_class,
                   worst_band=int(per_band.argmax()), best_band=int(per_band.argmin()),
                   board_vs_same_quantised_max_db=float(np.abs(Fb - Fq).max()),
                   same_quantised_vs_laptop_mean_db=float(np.abs(Fq - Fl_m).mean()),
                   input_effect_mean_db=float(np.abs(Fx - Fl_m).mean()),
                   laptop_quiet_band_level_db=float(np.median(Fl_m, axis=0).min()),
                   board_quiet_band_level_db=float(np.median(Fb, axis=0).min()))
        # classifier: train on LAPTOP features of the training clips (at this fs), test on the test clips
        Vl = clip_vectors(Fl_m, first, fs, win)
        Vb = clip_vectors(Fb, first, fs, win)
        pl = nearest_centroid(Vl[tr], y[tr], Vl[te])
        pb = nearest_centroid(Vl[tr], y[tr], Vb[te])
        res.update(acc_laptop_test=float((pl == y[te]).mean()), acc_board_test=float((pb == y[te]).mean()),
                   confusion_board=confusion(y[te], pb).tolist(), confusion_laptop=confusion(y[te], pl).tolist(),
                   agree_laptop_board=float((pl == pb).mean()))
        # 48 test clips is small: repeat with 50 different random clip splits
        al, ab = [], []
        for seed in range(50):
            tr2, te2 = split(seed)
            al.append((nearest_centroid(Vl[tr2], y[tr2], Vl[te2]) == y[te2]).mean())
            ab.append((nearest_centroid(Vl[tr2], y[tr2], Vb[te2]) == y[te2]).mean())
        al, ab = np.array(al), np.array(ab)
        res.update(acc50_laptop_mean=float(al.mean()), acc50_laptop_sd=float(al.std()),
                   acc50_board_mean=float(ab.mean()), acc50_board_sd=float(ab.std()),
                   acc50_drop_mean=float((al - ab).mean()), acc50_drop_sd=float((al - ab).std()))
        R[name] = res
        print(f"{name:14s} mean|d| {res['mean_abs_db']:6.2f} dB  worst {res['worst_abs_db']:6.1f} dB  "
              f"board-vs-sameQ max {res['board_vs_same_quantised_max_db']:.4f} dB  "
              f"acc laptop {res['acc_laptop_test']:.2f}  board {res['acc_board_test']:.2f}", flush=True)
    json.dump(R, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    plot(R, heat)


def plot(R, heat):
    INK2 = "#52514e"
    plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "font.size": 9,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    names = [n for n in SETTINGS if n in heat]
    vmax = max(np.percentile(heat[n], 99) for n in names)
    fig, axs = plt.subplots(len(names), 1, figsize=(8.5, 1.55 * len(names) + 0.8), sharex=True)
    for ax, n in zip(np.atleast_1d(axs), names):
        im = ax.imshow(heat[n], aspect="auto", cmap="Blues", vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_yticks(range(6), CLASSES, fontsize=7.5)
        ax.set_title(f"{LABEL[n]}: mean |board - laptop| = {R[n]['mean_abs_db']:.3f} dB, worst {R[n]['worst_abs_db']:.1f} dB",
                     fontsize=9, loc="left")
    np.atleast_1d(axs)[-1].set_xlabel("mel band (0 = 20 Hz ... 39 = fs/2)")
    cb = fig.colorbar(im, ax=axs, shrink=0.8, pad=0.02)
    cb.set_label("mean |difference| (dB)")
    fig.savefig(os.path.join(HERE, "fig11_difference_heatmaps.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8984"
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(names))
    al = [R[n]["acc50_laptop_mean"] * 100 for n in names]
    ab = [R[n]["acc50_board_mean"] * 100 for n in names]
    el = [R[n]["acc50_laptop_sd"] * 100 for n in names]
    eb = [R[n]["acc50_board_sd"] * 100 for n in names]
    ax.bar(x - 0.2, al, 0.38, yerr=el, color=GRAY, ecolor=INK2, capsize=3, label="test on laptop features")
    ax.bar(x + 0.2, ab, 0.38, yerr=eb, color=BLUE, ecolor=INK2, capsize=3, label="test on board features")
    for i, (a, b_, e1, e2) in enumerate(zip(al, ab, el, eb)):
        ax.text(i - 0.2, a + e1 + 1.5, f"{a:.0f}", ha="center", fontsize=8.5, color=INK2)
        ax.text(i + 0.2, b_ + e2 + 1.5, f"{b_:.0f}", ha="center", fontsize=8.5, color=INK2)
    ax.axhline(100 / 6, color=ORANGE, ls=":", lw=1.2, label="chance (1 in 6 = 17%)")
    ax.set_xticks(x, [LABEL[n] for n in names], fontsize=8.5)
    ax.set_ylabel("test accuracy (%), mean of 50 splits")
    ax.set_ylim(0, 110)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Nearest-centroid trained on laptop features: does the board's shift matter?", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig12_classifier.png"), dpi=150)
    plt.close(fig)
    print("wrote fig11, fig12")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["runs", "analyse"])
    ap.add_argument("--port")
    ap.add_argument("--speed", type=float, default=2.5)
    ap.add_argument("--only", nargs="*", default=[])
    a = ap.parse_args()
    if a.what == "runs":
        cmd_runs(a.port, a.speed, a.only)
    else:
        cmd_analyse()
