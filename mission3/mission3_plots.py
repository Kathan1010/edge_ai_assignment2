"""Mission 3 figures from mission3/results.json.  python mission3/mission3_plots.py"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results.json")))
BLUE, ORANGE, GRAY, INK2 = "#2a78d6", "#eb6834", "#8a8984", "#52514e"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e0", "font.size": 10,
})

# fig 8: compute time per frame, log scale
st, fa = R["starter_COM"]["run10"], R["fast_USB"]["run10"]
labels = ["starter\n(direct DFT)", "fast\n(FFT + tables)"]
vals = [st["compute_us_mean"], fa["compute_us_mean"]]
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(labels, vals, color=[ORANGE, BLUE], width=0.5)
ax.axhline(20000, color=GRAY, ls="--", lw=1.2)
ax.text(1.32, 20000 * 1.15, "budget: one hop = 20,000 us", color=INK2, fontsize=9, ha="right")
for b_, v in zip(bars, vals):
    ax.text(b_.get_x() + b_.get_width() / 2, v * 1.2, f"{v:,.0f} us", ha="center", color=INK2, fontsize=10)
ax.set_yscale("log")
ax.set_ylim(100, 1e7)
ax.set_ylabel("board time per frame (us, log)")
ax.set_title(f"Feature compute on the ESP32-S3: {st['compute_us_mean'] / fa['compute_us_mean']:,.0f}x faster", fontsize=10.5, loc="left")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig8_compute_time.png"), dpi=150); plt.close(fig)

# fig 9: speed sweep, samples lost vs speed, features off / on
sp = R["fast_USB"]["speeds"]
fig, ax = plt.subplots(figsize=(7, 4))
for key, col, lab, mk in (("feat_off", GRAY, "features off", "s"), ("feat_on", BLUE, "features on (fast features.h)", "o")):
    xs = [o["speed"] for o in sp[key]]
    ys = [100 * o["lost_samples"] / (o["audio_s"] * 16000) for o in sp[key]]
    ax.plot(xs, ys, "-" + mk, color=col, lw=2, ms=7, label=lab)
ax.axvline(1 / (fa["compute_us_mean"] / 20000), color=ORANGE, ls=":", lw=1.5)
ax.text(1 / (fa["compute_us_mean"] / 20000) * 0.97, 50, f"compute limit\n~{20000 / fa['compute_us_mean']:.0f}x real time",
        color=INK2, fontsize=9, ha="right")
ax.set_xscale("log")
ax.set_xticks([1, 2, 4, 6, 8, 16, 44], ["1", "2", "4", "6", "8", "16", "44"])
ax.set_xlabel("speed (x real time), USB port, 16 kHz int16")
ax.set_ylabel("samples lost (%)")
ax.set_ylim(-3, 100)
ax.set_title("Same limit with and without features: the pipe, not the compute, is the bottleneck", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig9_speed_limit.png"), dpi=150); plt.close(fig)
print("wrote fig8, fig9")
