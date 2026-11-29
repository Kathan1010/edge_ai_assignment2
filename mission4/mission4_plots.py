"""Mission 4: label-shift damage of the old firmware + figure.  python mission4/mission4_plots.py"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HOP, WIN, CLIP = 320, 480, 16000
BLUE, ORANGE, GRAY, INK2 = "#2a78d6", "#eb6834", "#8a8984", "#52514e"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e0", "font.size": 10,
})

old = np.load(os.path.join(HERE, "run_skip_old.npz"))["first_sample"].astype(np.int64)
new = np.load(os.path.join(HERE, "run_skip_new.npz"))["first_sample"].astype(np.int64)
skip = [10, 11, 200]
lost = [(k * HOP, (k + 1) * HOP) for k in skip]


def true_start(claimed):
    """Old firmware: where the audio of a frame really starts = claimed + samples lost before it."""
    # received sample r maps to original sample r + (samples lost before it)
    out = []
    for c in claimed:
        orig = c
        for a, b in lost:
            if orig >= a:
                orig += b - a
        out.append(orig)
    return np.array(out)


t_old = true_start(old)
claimed_clip = old // CLIP
true_clip = t_old // CLIP
wrong_clip = int((claimed_clip != true_clip).sum())
shifted = int((t_old != old).sum())
res = dict(old_frames=len(old), old_frames_with_wrong_position=shifted, old_frames_with_wrong_clip=wrong_clip,
           old_wrong_clip_per_clip=round(wrong_clip / 144, 2), new_frames=len(new),
           shift_after_first_gap=int(t_old[old >= 3200][0] - old[old >= 3200][0]),
           shift_after_second_gap=int(t_old[-1] - old[-1]))
json.dump(res, open(os.path.join(HERE, "label_shift.json"), "w"), indent=1)
print(res)

# figure: (real start - claimed start) along the stream, old vs new
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.step(old / CLIP, (t_old - old), where="post", color=ORANGE, lw=2, label="old firmware: label error")
ax.step(new / CLIP, np.zeros(len(new)), where="post", color=BLUE, lw=2, label="fixed firmware: label error")
for a, b in lost:
    ax.axvline(a / CLIP, color=GRAY, ls=":", lw=1)
ax.text(0.2 / 16, 900, "packets 10, 11 lost", color=INK2, fontsize=8.5)
ax.text(4.1, 1050, "packet 200 lost", color=INK2, fontsize=8.5)
ax.set_xscale("symlog", linthresh=1)
ax.set_xlim(0, 144)
ax.set_ylim(-80, 1200)
ax.set_xticks([0, 0.2, 0.5, 1, 4, 10, 50, 144], ["0", "0.2", "0.5", "1", "4", "10", "50", "144"])
ax.set_xlabel("position in the stream (s, symlog)")
ax.set_ylabel("real start - labelled start (samples)")
ax.set_title(f"Old firmware: every frame after a loss is labelled too early ({wrong_clip} frames get the wrong clip)",
             fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=9, loc="center right")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig10_label_shift.png"), dpi=150)
print("wrote fig10_label_shift.png")
