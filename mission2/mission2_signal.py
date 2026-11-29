"""
Mission 2, laptop half: aliasing and quantisation.  Team 19 (ByteCrew).
    python mission2/mission2_signal.py
Writes fig4..fig7 PNGs and signal_results.json into mission2/.
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from team_audio import clip_list, get_clip      # noqa: E402
from quant import quantise, dequantise, sqnr_db, clip_fraction   # noqa: E402

TEAM = 19
BLUE, ORANGE, AQUA, GRAY, INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#52514e"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e5e0", "font.size": 10,
})
R = {}
CLIPS = clip_list(TEAM)
SIL = [c for c, lab in CLIPS if lab == "_silence"]
WORD = [c for c, lab in CLIPS if lab == "on"]


def spectrum_db(x, fs):
    """Power spectrum in dB (Hann window), as the README clue suggests."""
    X = np.fft.rfft(x * np.hanning(len(x)))
    return np.fft.rfftfreq(len(x), 1 / fs), 10 * np.log10(np.abs(X) ** 2 + 1e-12)


def peaks(f, db, n=3, sep=60, fmin=100):
    """Strongest n peaks above fmin, at least sep Hz apart."""
    out = []
    for i in np.argsort(db)[::-1]:
        if f[i] < fmin:
            continue
        if all(abs(f[i] - p) > sep for p, _ in out):
            out.append((float(f[i]), float(db[i])))
        if len(out) == n:
            break
    return out


def alias(f, fs):
    """A tone at f shows up at its distance from the nearest whole multiple of fs."""
    return abs(f - round(f / fs) * fs)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, name), dpi=150)
    plt.close(fig)
    print("wrote", name)


# =============================================================== 1. aliasing
sil = SIL[0]
x48 = get_clip(TEAM, sil, fs=48000)
f48, d48 = spectrum_db(x48, 48000)
whine = peaks(f48, d48, n=1, fmin=1000)[0][0]
hum = float(f48[np.argmax(np.where(f48 < 200, d48, -999))])

x8n = get_clip(TEAM, sil, fs=8000, antialias=False)
x8a = get_clip(TEAM, sil, fs=8000, antialias=True)
f8, d8n = spectrum_db(x8n, 8000)
_, d8a = spectrum_db(x8a, 8000)
extra = peaks(f8, d8n, n=1, fmin=200)[0]
level_at = lambda f, d, fq: float(d[np.argmin(np.abs(f - fq))])

# the whine is the same tone in every silence clip?
whines = []
for c in SIL:
    ff, dd = spectrum_db(get_clip(TEAM, c, fs=48000), 48000)
    whines.append(peaks(ff, dd, n=1, fmin=1000)[0][0])

R["aliasing"] = dict(
    silence_clip=sil, whine_hz=whine, hum_hz=hum,
    whine_hz_all_silence_clips=sorted(set(round(w) for w in whines)),
    extra_peak_8k_nofilter_hz=extra[0], extra_peak_db=extra[1],
    predicted_alias_hz=alias(whine, 8000),
    level_at_alias_nofilter_db=level_at(f8, d8n, extra[0]),
    level_at_alias_filter_db=level_at(f8, d8a, extra[0]),
    alias_at_other_rates={fs: alias(whine, fs) for fs in (48000, 24000, 16000, 12000, 8000, 6000, 4000)},
)
print("whine", whine, "Hz; extra 8k peak", extra, "; predicted alias", alias(whine, 8000))

fig, axs = plt.subplots(3, 1, figsize=(7.5, 7.6), sharey=True)
for ax, (f, d, title, col) in zip(axs, [
        (f48, d48, f"48 kHz (no filter needed): whine at {whine:.0f} Hz, hum at {hum:.0f} Hz", BLUE),
        (f8, d8n, f"8 kHz, antialias=False: an extra peak at {extra[0]:.0f} Hz", ORANGE),
        (f8, d8a, "8 kHz, antialias=True: the extra peak is gone", AQUA)]):
    ax.plot(f / 1000, d, color=col, lw=0.9)
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlim(0, 24)
    ax.set_ylabel("power (dB)")
axs[0].annotate(f"whine {whine:.0f} Hz", (whine / 1000, level_at(f48, d48, whine)), xytext=(10, -5),
                textcoords="offset points", color=INK2, fontsize=9)
axs[1].annotate(f"{extra[0]:.0f} Hz = |{whine:.0f} - 8000|\n(the whine, folded)", (extra[0] / 1000, extra[1]),
                xytext=(12, -22), textcoords="offset points", color=INK2, fontsize=9)
for ax in axs[1:]:
    ax.axvline(4, color=GRAY, ls="--", lw=1)
    ax.text(4.3, -55, "Nyquist = 4 kHz: nothing above\nthis exists at fs = 8 kHz", color=INK2, fontsize=8, va="top")
axs[-1].set_xlabel("frequency (kHz)")
save(fig, "fig4_aliasing_spectra.png")

# =============================================================== 2. SQNR
allx = {c: get_clip(TEAM, c, fs=16000, antialias=True) for c, _ in CLIPS}
peak_all = max(float(np.abs(x).max()) for x in allx.values())
p999 = float(np.percentile(np.abs(np.concatenate(list(allx.values()))), 99.99))
word, silc = allx[WORD[0]], allx[SIL[0]]

rows = []
for fmt in ("i16", "i8"):
    for S in (1.0, 0.75, 0.5, 0.25, 0.1):
        for name, x in (("word", word), ("silence", silc)):
            xh = dequantise(quantise(x, fmt, S), fmt, S)
            rows.append(dict(fmt=fmt, S=S, clip=name, sqnr_db=sqnr_db(x, xh), clipped_pct=100 * clip_fraction(x, S)))
R["sqnr_table"] = rows
R["levels"] = dict(peak_all_144=peak_all, p9999_all=p999,
                   word_clip=WORD[0], word_peak=float(np.abs(word).max()), word_rms=float(np.sqrt(np.mean(word ** 2))),
                   silence_clip=SIL[0], silence_peak=float(np.abs(silc).max()), silence_rms=float(np.sqrt(np.mean(silc ** 2))))
for r in rows:
    print(f"  {r['fmt']} S={r['S']:<5} {r['clip']:8s} SQNR {r['sqnr_db']:6.1f} dB  clipped {r['clipped_pct']:.3f}%")

# S sweep over ALL clips (mean SQNR per class group) for int8 and int16
Ss = np.round(np.geomspace(0.05, 1.0, 40), 4)
sweep = {}
for fmt in ("i8", "i16"):
    for grp, ids in (("words", [c for c, l in CLIPS if l != "_silence"]), ("silence", SIL)):
        vals, clips = [], []
        for S in Ss:
            s, k = [], []
            for c in ids:
                x = allx[c]
                s.append(sqnr_db(x, dequantise(quantise(x, fmt, S), fmt, S)))
                k.append(clip_fraction(x, S))
            vals.append(float(np.mean(s)))
            clips.append(float(100 * np.mean(k)))
        sweep[f"{fmt}_{grp}"] = dict(S=Ss.tolist(), sqnr=vals, clipped_pct=clips)
R["S_sweep"] = sweep

fig, ax = plt.subplots(figsize=(7.5, 4.4))
for key, col, ls, lab in (("i16_words", BLUE, "-", "int16, word clips"), ("i16_silence", BLUE, ":", "int16, silence clips"),
                          ("i8_words", ORANGE, "-", "int8, word clips"), ("i8_silence", ORANGE, ":", "int8, silence clips")):
    ax.plot(sweep[key]["S"], sweep[key]["sqnr"], ls, color=col, lw=2, label=lab)
ax.axvline(peak_all, color=GRAY, ls="--", lw=1)
ax.text(peak_all * 1.03, 5, f"loudest sample in all\n144 clips = {peak_all:.2f}", fontsize=8, color=INK2)
ax.set_xscale("log")
ax.set_xlabel("scale S (log)  -  smaller S = finer steps, but louder samples clip")
ax.set_ylabel("mean SQNR (dB)")
ax.set_title("SQNR vs scale S, averaged over team 19's clips (16 kHz)", fontsize=10.5, loc="left")
ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.14, 0.72))
save(fig, "fig5_sqnr_vs_scale.png")

# =============================================================== 3. what clipping looks like (int8, word clip)
fig, ax = plt.subplots(figsize=(7.5, 3.6))
t = np.arange(len(word)) / 16000
seg = slice(int(np.argmax(np.abs(word))) - 160, int(np.argmax(np.abs(word))) + 160)
ax.plot(t[seg] * 1000, word[seg], color=GRAY, lw=2.5, label="original")
for S, col in ((1.0, BLUE), (0.25, ORANGE)):
    ax.plot(t[seg] * 1000, dequantise(quantise(word, "i8", S), "i8", S)[seg], color=col, lw=1.2,
            label=f"int8, S = {S}")
ax.set_xlabel("time (ms)")
ax.set_ylabel("amplitude")
ax.set_title("int8 around the loudest moment of a word: S = 0.25 clips the peaks", fontsize=10.5, loc="left")
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
save(fig, "fig6_int8_clipping.png")

# =============================================================== 4. data size
R["sizes"] = {f"{fs // 1000}k_{fmt}": fs * b * 144 for fs in (16000, 8000) for fmt, b in (("f32", 4), ("i16", 2), ("i8", 1))}

with open(os.path.join(HERE, "signal_results.json"), "w") as f:
    json.dump(R, f, indent=1)
print("saved signal_results.json")
print(json.dumps({k: R[k] for k in ("aliasing", "levels", "sizes")}, indent=1))
