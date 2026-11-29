"""
Mission 1 -- The pipe.  Team 19 (ByteCrew).

How many bytes per second really reach the board, on each USB port, and what
does the data type do to that?

Every run uses feat=False and store="none", so the board only receives.

We measure throughput on BOTH sides of the link:
  laptop side : bytes_sent / send_seconds
                (can be optimistic: pyserial's write() may return while bytes are
                 still sitting in the OS / driver buffer)
  board side  : bytes that actually arrived / board's own clock (summary "ms" =
                time from the first byte received to the END frame)
The board-side number is the honest one.

Usage:
    python mission1/mission1_pipe.py --com COM9                 # COM port only
    python mission1/mission1_pipe.py --com COM9 --usb COM10     # both ports
Results go to mission1/results_<port>.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # so we can import board_link / team_audio
from board_link import Board                       # noqa: E402
from team_audio import clip_list, get_clip         # noqa: E402

TEAM = 19
HEADER_CRC = 13          # bytes of framing per packet: A5 5A + type + seq(4) + len(2) + crc(4)
FMT_BYTES = {"f32": 4, "i16": 2, "i8": 1}


# ---------------------------------------------------------------- audio
_AUDIO = {}


def team_audio(fs, n_clips):
    """Concatenate the first n_clips of team 19's clips at sampling rate fs (filter on)."""
    key = (fs, n_clips)
    if key not in _AUDIO:
        ids = [cid for cid, _ in clip_list(TEAM)][:n_clips]
        _AUDIO[key] = np.concatenate([get_clip(TEAM, cid, fs=fs, antialias=True) for cid in ids])
    return _AUDIO[key]


def pack(x, fmt):
    """Minimal packer, scale S = 1 (Mission 2 writes the proper quantiser)."""
    if fmt == "f32":
        return x.astype("<f4").tobytes()
    b = 16 if fmt == "i16" else 8
    qmax = 2 ** (b - 1) - 1
    q = np.clip(np.round(x * qmax), -qmax - 1, qmax)
    return q.astype("<i2" if fmt == "i16" else np.int8).tobytes()


# ---------------------------------------------------------------- board helpers
def _ping_clean(b):
    """Bytes sent at the wrong baud arrive as garbage and sit in the board's line
    buffer, so the next PING becomes 'ERR unknown command: <garbage>PING'.
    Send a bare newline first to flush that line, then ping."""
    b.ser.write(b"\n")
    time.sleep(0.05)
    b.ser.reset_input_buffer()
    return b.ping()


def open_board(port, want_baud=None):
    """Open the port. The COM port may be left at any baud by an earlier run,
    so try the likely ones until PING answers."""
    for baud in (921600, 115200, 2000000):
        try:
            b = Board(port, baud=baud, timeout=1.0)
            if _ping_clean(b):
                break
            b.close()
        except Exception:
            try:
                b.close()
            except Exception:
                pass
    else:
        raise RuntimeError(f"no PONG from {port} at any baud")
    b.ser.timeout = 5.0
    if want_baud and b.ser.baudrate != want_baud:
        b.set_baud(want_baud)
        if not _ping_clean(b):
            raise RuntimeError(f"board did not answer after BAUD {want_baud}")
    return b


def run(b, payload, fs, fmt, speed, spp):
    """One stream, receive-only. Returns the numbers we care about."""
    r = b.stream(payload, fs=fs, fmt=fmt, feat=False, store="none",
                 speed=speed, samples_per_packet=spp)
    bd = r["board"] or {}
    n_samples = len(payload) // FMT_BYTES[fmt]
    n_packets = -(-n_samples // spp)                       # ceil
    wire = len(payload) + (n_packets + 1) * HEADER_CRC      # +1 for the END frame
    ms = bd.get("ms", 0) or 0
    lost_samples = n_samples - bd.get("samples", 0)
    return dict(
        fs=fs, fmt=fmt, speed=speed, spp=spp,
        payload_bytes=len(payload), wire_bytes=wire, audio_s=r["audio_seconds"],
        laptop_s=r["send_seconds"], board_ms=ms,
        laptop_Bps=len(payload) / r["send_seconds"] if r["send_seconds"] else None,
        board_payload_Bps=len(payload) / (ms / 1000) if ms else None,
        board_wire_Bps=wire / (ms / 1000) if ms else None,
        frames_ok=bd.get("frames_ok"), packets=n_packets + 1,
        seq_gaps=bd.get("seq_gaps"), bad_crc=bd.get("bad_crc"), bad_len=bd.get("bad_len"),
        uart_errors=bd.get("uart_errors"), samples=bd.get("samples"),
        lost_samples=lost_samples, why=bd.get("why"),
        ok=(bd.get("why") == "end" and lost_samples == 0 and not bd.get("seq_gaps")
            and not bd.get("bad_crc")),
    )


def show(tag, m):
    bw = m["board_wire_Bps"]
    print(f"  {tag:34s} board {bw/1000 if bw else 0:8.1f} kB/s   laptop {(m['laptop_Bps'] or 0)/1000:8.1f} kB/s"
          f"   gaps={m['seq_gaps']} crc={m['bad_crc']} uart_err={m['uart_errors']} lost={m['lost_samples']}"
          f"  {'OK' if m['ok'] else 'LOSS/' + str(m['why'])}", flush=True)


# ---------------------------------------------------------------- experiments
def experiments(port, kind, results):
    """kind = 'COM' (UART bridge, baud matters) or 'USB' (native USB, baud ignored)."""
    bauds = [115200, 921600, 2000000] if kind == "COM" else [None]

    # 1. raw speed vs baud, speed=0, i16 16 kHz, 320 samples/packet, 3 repeats
    results["speed_vs_baud"] = []
    for baud in bauds:
        b = open_board(port, baud)
        # aim for ~4 s of transfer at the predicted rate, so slow links don't take forever
        guess = (baud / 10) if baud else 500_000
        n_clips = int(np.clip(round(4 * guess / 32000), 2, 144))
        payload = pack(team_audio(16000, n_clips), "i16")
        for rep in range(3):
            m = run(b, payload, 16000, "i16", speed=0, spp=320)
            m.update(port=kind, baud=baud, rep=rep)
            results["speed_vs_baud"].append(m)
            show(f"{kind} baud={baud} rep={rep} ({n_clips} s audio)", m)
        b.close()

    # 2. samples_per_packet sweep, speed=0, i16 16 kHz
    results["spp_sweep"] = []
    for baud in ([921600] if kind == "COM" else [None]):
        b = open_board(port, baud)
        n_clips = 8 if kind == "COM" else 20
        payload = pack(team_audio(16000, n_clips), "i16")
        for spp in (8, 64, 320, 1024):
            for rep in range(2):
                m = run(b, payload, 16000, "i16", speed=0, spp=spp)
                m.update(port=kind, baud=baud, rep=rep)
                results["spp_sweep"].append(m)
                show(f"{kind} baud={baud} spp={spp} rep={rep}", m)
        b.close()

    # 3. real-time table at speed=1: 3 s of audio per combination
    results["realtime"] = []
    combos = [(16000, "f32"), (16000, "i16"), (16000, "i8"), (8000, "i16"), (8000, "i8")]
    for baud in bauds:
        b = open_board(port, baud)
        for fs, fmt in combos:
            payload = pack(team_audio(fs, 3), fmt)
            m = run(b, payload, fs, fmt, speed=1.0, spp=320)
            m["needed_Bps"] = fs * FMT_BYTES[fmt] * (1 + HEADER_CRC / (320 * FMT_BYTES[fmt]))
            # kept up = board received everything, and not much later than real time
            m["kept_up"] = m["ok"] and m["board_ms"] / 1000 <= m["audio_s"] * 1.10
            m.update(port=kind, baud=baud)
            results["realtime"].append(m)
            show(f"{kind} baud={baud} RT {fs//1000}k {fmt}", m)
            print(f"      board took {m['board_ms']/1000:.2f} s for {m['audio_s']:.0f} s of audio"
                  f" -> {'keeps up' if m['kept_up'] else 'FALLS BEHIND'}", flush=True)
        b.close()

    # leave the COM port at the sketch's default so the next tool finds it
    if kind == "COM":
        b = open_board(port, 921600)
        b.close()


def speed_sweep(port, kind, results):
    """At speed=0 the USB port loses data (the laptop out-runs the sketch and the
    board drops bytes when its receive buffer is full). Find the fastest paced
    rate with ZERO loss: stream 4 s of 16 kHz int16 at speed = 1, 2, 4, ... x real time."""
    results["speed_sweep"] = []
    b = open_board(port, 921600 if kind == "COM" else None)
    payload = pack(team_audio(16000, 4), "i16")
    for speed in (1, 2, 3, 4, 6, 8, 10, 12, 14, 16):
        for rep in range(2):
            m = run(b, payload, 16000, "i16", speed=speed, spp=320)
            m["offered_Bps"] = 32000 * speed
            m.update(port=kind, rep=rep)
            results["speed_sweep"].append(m)
            show(f"{kind} speed={speed:>2}x offered {32*speed:4d} kB/s rep={rep}", m)
    b.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--com", help="COM (UART bridge) port, e.g. COM9")
    ap.add_argument("--usb", help="native USB port")
    ap.add_argument("--sweep-only", action="store_true",
                    help="only run the speed sweep and add it to the existing results file")
    a = ap.parse_args()
    if not (a.com or a.usb):
        ap.error("give --com and/or --usb")
    for port, kind in ((a.com, "COM"), (a.usb, "USB")):
        if not port:
            continue
        print(f"\n=== {kind} port {port} ===", flush=True)
        out = os.path.join(HERE, f"results_{kind}.json")
        if a.sweep_only:
            with open(out) as f:
                results = json.load(f)
            speed_sweep(port, kind, results)
            with open(out, "w") as f:
                json.dump(results, f, indent=1, default=float)
            print(f"updated {out}")
            continue
        results = {"port": port, "kind": kind, "team": TEAM, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        experiments(port, kind, results)
        speed_sweep(port, kind, results)
        with open(out, "w") as f:
            json.dump(results, f, indent=1, default=float)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
