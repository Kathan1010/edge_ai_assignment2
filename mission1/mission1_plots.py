"""
Mission 1 plots and tables, from results_COM.json and results_USB.json.
    python mission1/mission1_plots.py
Writes fig1_speed_vs_baud.png, fig2_packet_size.png, fig3_usb_speed_sweep.png
and realtime_table.md into mission1/.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COM = json.load(open(os.path.join(HERE, "results_COM.json")))
USB = json.load(open(os.path.join(HERE, "results_USB.json")))

BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8984"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e5e0", "grid.linewidth": 0.8, "font.size": 10,
})
HDR = 13


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, name), dpi=150)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- fig 1: speed vs baud
usb_max = max(m["board_wire_Bps"] for m in USB["speed_sweep"] if m["ok"])
usb_push = np.median([m["laptop_Bps"] for m in USB["speed_vs_baud"]])
bauds = np.array([115200, 921600, 2000000])
meas = {bd: [m["board_wire_Bps"] for m in COM["speed_vs_baud"] if m["baud"] == bd] for bd in bauds}

fig, ax = plt.subplots(figsize=(7, 4.2))
xs = np.logspace(np.log10(80_000), np.log10(3_000_000), 50)
ax.plot(xs, xs / 10 / 1000, "--", color=GRAY, lw=1.5, label="UART theory: baud / 10")
ax.plot(bauds, [np.median(meas[b]) / 1000 for b in bauds], "-o", color=BLUE, lw=2, ms=8,
        label="COM port (CH343 bridge), measured")
ax.axhline(usb_max / 1000, color=ORANGE, lw=2, label="USB port, fastest with zero loss")
ax.axhline(usb_push / 1000, color=ORANGE, lw=2, ls=":", label="USB port, laptop push at speed=0 (lossy)")
for b in bauds:
    v = np.median(meas[b]) / 1000
    ax.annotate(f"{v:.1f} kB/s", (b, v), textcoords="offset points", xytext=(8, -14), color=INK2, fontsize=9)
ax.annotate(f"{usb_max/1000:.0f} kB/s", (2_300_000, usb_max / 1000), textcoords="offset points",
            xytext=(0, 5), color=INK2, fontsize=9)
ax.annotate(f"~{usb_push/1000:.0f} kB/s", (2_300_000, usb_push / 1000), textcoords="offset points",
            xytext=(0, 5), color=INK2, fontsize=9)
ax.set_xscale("log")
ax.set_xlabel("Baud rate set on the port")
ax.set_ylabel("Bytes per second reaching the board (kB/s)")
ax.set_title("Throughput vs baud: the COM port follows baud/10; the USB port ignores baud", fontsize=10.5, loc="left")
ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, 0.80))
ax.set_ylim(0, 500)
save(fig, "fig1_speed_vs_baud.png")

# ---------------------------------------------------------------- fig 2: packet size (COM 921600)
spps = [8, 64, 320, 1024]
good = [np.median([m["board_payload_Bps"] for m in COM["spp_sweep"] if m["spp"] == s]) / 1000 for s in spps]
wire = [np.median([m["board_wire_Bps"] for m in COM["spp_sweep"] if m["spp"] == s]) / 1000 for s in spps]
xs = np.logspace(np.log10(6), np.log10(1500), 60)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(xs, 92.16 * (2 * xs) / (2 * xs + HDR), "--", color=GRAY, lw=1.5,
        label="prediction: 92.16 kB/s x payload/(payload + 13)")
ax.plot(spps, wire, "-o", color=BLUE, lw=2, ms=8, label="all bytes on the wire (incl. header + CRC)")
ax.plot(spps, good, "-o", color=ORANGE, lw=2, ms=8, label="audio bytes only (useful payload)")
for s, g in zip(spps, good):
    ax.annotate(f"{g:.0f}", (s, g), textcoords="offset points", xytext=(6, -14), color=INK2, fontsize=9)
ax.set_xscale("log")
ax.set_xticks(spps, [str(s) for s in spps])
ax.set_xlabel("samples_per_packet (int16, 16 kHz; COM port at 921,600 baud)")
ax.set_ylabel("kB/s reaching the board")
ax.set_title("Small packets waste the pipe on the 13-byte header + CRC", fontsize=10.5, loc="left")
ax.set_ylim(0, 105)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
save(fig, "fig2_packet_size.png")

# ---------------------------------------------------------------- fig 3: USB speed sweep
sw = USB["speed_sweep"]
speeds = sorted({m["speed"] for m in sw})
offered = [s * 32 for s in speeds]
lost_pct = [np.mean([m["lost_samples"] / (m["payload_bytes"] / 2) * 100 for m in sw if m["speed"] == s]) for s in speeds]
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(offered, lost_pct, "-o", color=ORANGE, lw=2, ms=8, label="USB port")
last_ok = max(m["speed"] for m in sw if m["ok"])
ax.axvline(last_ok * 32, color=GRAY, lw=1, ls="--")
ax.annotate(f"last zero-loss run: {last_ok:g}x real time\n(offered {last_ok*32:g} kB/s, board received {usb_max/1000:.0f} kB/s)",
            (last_ok * 32, 70), textcoords="offset points", xytext=(-200, 0), color=INK2, fontsize=9)
ax.set_xlabel("Offered rate (kB/s) = 32 kB/s x speed  (16 kHz int16, 4 s of audio)")
ax.set_ylabel("Samples lost (%)")
ax.set_title("USB port: zero loss up to 8x real time; data dropped beyond that", fontsize=10.5, loc="left")
ax.set_ylim(-2, 100)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
save(fig, "fig3_usb_speed_sweep.png")

# ---------------------------------------------------------------- real-time table
combos = [(16000, "f32"), (16000, "i16"), (16000, "i8"), (8000, "i16"), (8000, "i8")]
need = {c: c[0] * {"f32": 4, "i16": 2, "i8": 1}[c[1]] for c in combos}
rows = [("COM 115,200", COM, 115200), ("COM 921,600", COM, 921600),
        ("COM 2,000,000", COM, 2000000), ("USB", USB, None)]
lines = ["| Port | " + " | ".join(f"{fs//1000}k {f} ({need[(fs, f)]/1000:.0f} kB/s)" for fs, f in combos) + " |",
         "|---|" + "---|" * len(combos)]
for name, R, baud in rows:
    cells = []
    for fs, f in combos:
        m = next(m for m in R["realtime"] if m["fs"] == fs and m["fmt"] == f and m.get("baud") == baud)
        cells.append(("yes" if m["kept_up"] else "NO") + f" ({m['board_ms']/1000:.2f} s for 3 s)")
    lines.append(f"| {name} | " + " | ".join(cells) + " |")
open(os.path.join(HERE, "realtime_table.md"), "w").write(
    "Real-time test: 3 s of team 19 audio at speed=1, 320 samples/packet.\n"
    "'yes' = every sample arrived and the board finished within 10% of real time.\n\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
