"""
demo_run.py -- the one continuous run for the demo video.  Team 19 (ByteCrew).

    python demo_run.py --port COM9            # real time (speed 1), about 4-5 minutes in total

Steps (as the submission form asks):
  1. board connected: info() with PSRAM and file-system size
  2. stream all 144 clips with our memo settings (16 kHz, filter on, int16, S = 0.75, 30/20 ms, 40 log-mels)
  3. the board's summary: frames received, bad CRCs, sequence gaps, features sent, compute time per frame
  4. SAVE to flash
  5. unplug the board and plug it back in (the script waits and prints the clock times)
  6. dump("flash") and the CRC check against what we sent
  7. loss counts, and the dataset file opened with frames per class

The clock on the left ([mm:ss]) counts from the start of the script: use it for the
"unplug / replug" timestamp the form asks for (add the time the recording started before the script).
"""
import argparse
import json
import os
import sys
import threading
import time
import zlib

import numpy as np
import serial.tools.list_ports

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "mission2")]
from board_link import Board                          # noqa: E402
from team_audio import CLASSES, clip_list, get_clip   # noqa: E402
from quant import quantise, pack                      # noqa: E402

TEAM, FS, FMT, S = 19, 16000, "i16", 0.75
WIN, HOP, NFFT, MELS, SPP = 480, 320, 512, 40, 320
T0 = time.time()


def clock():
    s = int(time.time() - T0)
    return f"[{s // 60:02d}:{s % 60:02d}]"


def say(msg=""):
    print(f"{clock()} {msg}", flush=True)


def step(n, title):
    print("", flush=True)
    print("=" * 78, flush=True)
    say(f"STEP {n}: {title}")
    print("=" * 78, flush=True)


def open_board(port):
    b = Board(port, timeout=5.0)
    b.ser.write(b"\n"); time.sleep(0.05); b.ser.reset_input_buffer()
    return b


def port_present(port):
    return any(p.device == port for p in serial.tools.list_ports.comports())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM9")
    ap.add_argument("--speed", type=float, default=1.0, help="1 = real time")
    ap.add_argument("--pause", action="store_true", help="wait for Enter between steps (for the video)")
    a = ap.parse_args()

    def wait(next_step):
        if a.pause:
            input(f"{clock()}   ... press Enter for {next_step} ")

    say("Team 19 (ByteCrew) - The Doorbell's Ears - demo run")
    say(f"settings: fs={FS} Hz, anti-alias filter ON, {FMT}, scale S={S}, win={WIN} hop={HOP} nfft={NFFT}, "
        f"{MELS} log-mels, {SPP} samples/packet, speed={a.speed}x ({'real time' if a.speed == 1 else 'faster than real time'})")

    # ------------------------------------------------------------------ 1
    step(1, "board connected - info()")
    for p in serial.tools.list_ports.comports():
        say(f"  port {p.device:6s} {p.description}")
    b = open_board(a.port)
    info = b.info()
    say(f"  CPU {info['cpu_mhz']} MHz")
    say(f"  PSRAM size        {info['psram_size']:>12,} bytes   (free {info['psram_free']:,})")
    say(f"  flash chip        {info['flash_chip']:>12,} bytes")
    say(f"  file system total {info['fs_total']:>12,} bytes   (used {info['fs_used']:,})")
    say(f"  largest SRAM block {info['heap_largest']:>11,} bytes")
    wait("STEP 2 (stream all 144 clips)")

    # ------------------------------------------------------------------ 2
    step(2, "stream all 144 clips")
    say("  building the audio: 144 clips x 1 s from team_audio.py (team 19), quantised to int16 with S = 0.75 ...")
    x = np.concatenate([get_clip(TEAM, c, fs=FS, antialias=True) for c, _ in clip_list(TEAM)])
    payload = pack(quantise(x, FMT, S), FMT)
    crc_sent = zlib.crc32(payload)
    n_samples = len(payload) // 2
    say(f"  {n_samples:,} samples = {len(payload):,} bytes; CRC-32 of what we send = {crc_sent:08x}")
    say(f"  streaming at {a.speed}x -> about {n_samples / FS / a.speed:.0f} s; features computed ON THE BOARD ...")
    done = threading.Event()

    def ticker():
        while not done.wait(15):
            say(f"  ... streaming, {time.time() - t_start:5.0f} s of {n_samples / FS / a.speed:.0f} s")

    t_start = time.time()
    threading.Thread(target=ticker, daemon=True).start()
    r = b.stream(payload, fs=FS, fmt=FMT, scale=S, win=WIN, hop=HOP, nfft=NFFT, mels=MELS, feat=True,
                 store="psram", max_bytes=len(payload), speed=a.speed, samples_per_packet=SPP)
    done.set()
    say(f"  stream finished in {time.time() - t_start:.1f} s")

    # ------------------------------------------------------------------ 3
    step(3, "the board's summary")
    bd = r["board"]
    rows = [("packets accepted (7,200 data + END)", bd["frames_ok"]), ("bad CRCs", bd["bad_crc"]),
            ("sequence gaps", bd["seq_gaps"]), ("UART errors", bd["uart_errors"]),
            ("samples received", f"{bd['samples']:,}"), ("lost samples", bd.get("lost_samples")),
            ("gap list", bd.get("gap_at")), ("feature frames sent", f"{bd['features']:,}"),
            ("compute per frame, average", f"{bd['avg_us']} us   (budget 20,000 us)"),
            ("compute per frame, worst", f"{bd['max_us']} us"), ("stored in", f"{bd['where']}: {bd['stored']:,} bytes")]
    for k, v in rows:
        say(f"  {k:38s} {v}")
    say(f"  laptop side: feature frames received {len(r['features']):,} of {r['expected_features']:,} expected, "
        f"bad CRC on the way back {r['bad_crc_back']}")
    wait("STEP 4 (SAVE to flash)")

    # ------------------------------------------------------------------ 4
    step(4, "SAVE to flash")
    sv = b.save()
    say(f"  SAVE: {sv['n']:,} bytes written in {sv['us'] / 1e6:.1f} s, CRC of the file on flash = {sv['crc']:08x}")
    say(f"  CRC we sent = {crc_sent:08x}  ->  {'MATCH' if sv['crc'] == crc_sent else 'MISMATCH'}")
    b.close()

    # ------------------------------------------------------------------ 5
    step(5, "UNPLUG the board now, then plug it back in")
    say(f"  waiting for {a.port} to disappear ...")
    while port_present(a.port):
        time.sleep(0.2)
    t_unplug = clock()
    say(f"  >>> UNPLUGGED at {t_unplug}   (power is off: PSRAM is now empty)")
    say("  plug the board back in ...")
    while not port_present(a.port):
        time.sleep(0.2)
    t_replug = clock()
    say(f"  >>> PLUGGED BACK IN at {t_replug}")
    time.sleep(2.0)                                         # let it boot
    b = None
    for _ in range(20):
        try:
            b = open_board(a.port)
            if b.ping():
                break
            b.close()
        except Exception:
            pass
        time.sleep(0.5)

    # ------------------------------------------------------------------ 6
    step(6, "dump(\"flash\") and the CRC check")
    info2 = b.info()
    say(f"  after the power cut: PSRAM copy = {b.crc('psram')['n']} bytes (gone), "
        f"flash file system used = {info2['fs_used']:,} bytes")
    say("  reading the whole recording back from flash ...")
    t = time.time()
    data = b.dump("flash")
    crc_back = zlib.crc32(data)
    say(f"  dump: {len(data):,} bytes in {time.time() - t:.1f} s")
    say(f"  CRC of what came back from flash = {crc_back:08x}")
    say(f"  CRC of what we sent              = {crc_sent:08x}")
    say(f"  -> {'MATCH: the recording survived the power cut' if crc_back == crc_sent else 'MISMATCH'}"
        f"; byte-for-byte identical: {data == payload}")
    b.close()
    wait("STEP 7 (loss counts and the dataset)")

    # ------------------------------------------------------------------ 7
    step(7, "loss counts and the dataset")
    n_frames = 1 + (n_samples - WIN) // HOP
    first = r["first_sample"].astype(np.int64)
    acc = [("data packets", 7200, r["packets_sent"]), ("packets accepted incl. END", 7201, bd["frames_ok"]),
           ("sequence gaps", 0, bd["seq_gaps"]), ("bad CRCs", 0, bd["bad_crc"]), ("UART errors", 0, bd["uart_errors"]),
           ("samples", n_samples, bd["samples"]), ("feature frames", n_frames, len(first)),
           ("frames on the 320-sample grid", n_frames, int((first % HOP == 0).sum())),
           ("bad CRCs on the way back", 0, r["bad_crc_back"])]
    say(f"  {'quantity':32s} {'expected':>10s} {'measured':>10s}")
    for k, e, m in acc:
        say(f"  {k:32s} {e:>10,} {m:>10,}   {'OK' if e == m else '<-- CHECK'}")
    # label every frame by the clip that holds its first sample; flag frames that straddle two clips
    labels = np.array([lab for _, lab in clip_list(TEAM)])
    clip_ids = np.array([c for c, _ in clip_list(TEAM)])
    start, end = first // FS, (first + WIN - 1) // FS
    out = os.path.join(HERE, "team19_dataset.npz")
    np.savez_compressed(out, features=r["features"].astype(np.float32), label=labels[start],
                        label_index=np.array([CLASSES.index(l) for l in labels[start]]), clip_id=clip_ids[start],
                        first_sample=first, straddle=start != end, classes=np.array(CLASSES),
                        settings=json.dumps(dict(team=TEAM, fs=FS, antialias=True, fmt=FMT, scale=S, win=WIN, hop=HOP,
                                                 nfft=NFFT, mels=MELS, mfcc=0, samples_per_packet=SPP,
                                                 speed=a.speed, port=a.port, source="demo_run.py")))
    say(f"  saved {os.path.basename(out)}; opening it again:")
    d = np.load(out)
    say(f"  features {d['features'].shape}, labels {d['label'].shape}, straddling frames {int(d['straddle'].sum())}")
    say(f"  {'class':10s} {'frames':>7s} {'clean (not straddling)':>24s}")
    for c in CLASSES:
        m = d["label"] == c
        say(f"  {c:10s} {int(m.sum()):>7,} {int((m & ~d['straddle']).sum()):>24,}")
    say(f"  {'total':10s} {len(d['label']):>7,} {int((~d['straddle']).sum()):>24,}")
    print("", flush=True)
    say(f"done. Unplugged at {t_unplug}, plugged back in at {t_replug} (script clock).")


if __name__ == "__main__":
    main()
