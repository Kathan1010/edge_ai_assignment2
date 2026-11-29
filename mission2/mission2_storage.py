"""
Mission 2, board half: where to keep the recording.  Team 19 (ByteCrew).

    python mission2/mission2_storage.py --port COM10 sram      # longest recording in SRAM
    python mission2/mission2_storage.py --port COM10 psram     # same in PSRAM (or the refusal)
    python mission2/mission2_storage.py --port COM10 all144    # stream all 144 clips to PSRAM, SAVE, CRC
    python mission2/mission2_storage.py --port COM10 verify    # after unplug/replug: DUMP flash + CRC

Our chosen format (see the report): 16 kHz, anti-alias filter on, int16, S = 0.75.
Streams at speed=4 (we measured zero loss up to 8x real time on USB).
"""
import argparse
import json
import os
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from board_link import Board                      # noqa: E402
from team_audio import clip_list, get_clip        # noqa: E402
from quant import to_wire                         # noqa: E402

TEAM, FS, FMT, S, SPEED = 19, 16000, "i16", 0.75, 4.0
LOG = os.path.join(HERE, "storage_results.json")


def log(key, value):
    d = json.load(open(LOG)) if os.path.exists(LOG) else {}
    d[key] = value
    json.dump(d, open(LOG, "w"), indent=1)


def audio(n_clips):
    ids = [c for c, _ in clip_list(TEAM)][:n_clips]
    return np.concatenate([get_clip(TEAM, c, fs=FS, antialias=True) for c in ids])


def open_board(port):
    b = Board(port, timeout=5.0)
    b.ser.write(b"\n"); time.sleep(0.05); b.ser.reset_input_buffer()   # clear any half line
    return b


def try_store(b, where, seconds, max_bytes=None):
    """Stream `seconds` of audio into `where`. Returns the board summary or the error text."""
    payload = to_wire(audio(max(1, int(np.ceil(seconds))))[: int(seconds * FS)], FMT, S)
    try:
        r = b.stream(payload, fs=FS, fmt=FMT, scale=S, feat=False, store=where,
                     max_bytes=max_bytes or len(payload), speed=SPEED)
    except RuntimeError as e:
        return dict(seconds=seconds, asked=max_bytes or len(payload), error=str(e))
    bd = r["board"]
    return dict(seconds=seconds, asked=max_bytes or len(payload), sent=len(payload), stored=bd["stored"],
                store_full=bd["store_full"], where=bd["where"], lost=len(payload) // 2 - bd["samples"],
                crc_sent=f"{zlib.crc32(payload):08x}")


def cmd_sram(b):
    info = b.info()
    print("INFO:", info)
    largest = info["heap_largest"]
    print(f"largest free SRAM block = {largest:,} B  ->  predicted {largest / (FS * 2):.2f} s of 16 kHz int16")
    res = []
    for sec in (2, 4, 6, 6.3, 6.5, 7, 8):
        r = try_store(b, "sram", sec)
        res.append(r)
        print(" ", r)
    # exactly at the limit
    for asked in (largest, largest + 1):
        r = try_store(b, "sram", 6.0, max_bytes=asked)
        res.append(r)
        print(" ", r)
    log("sram", dict(info=info, runs=res))


def cmd_psram(b):
    info = b.info()
    print("INFO:", info)
    res = []
    for sec in (5, 30, 144):
        r = try_store(b, "psram", sec)
        res.append(r)
        print(" ", r)
        if "error" in r:
            break
    # the largest PSRAM block, if any
    info2 = b.info()
    log("psram", dict(info=info, runs=res, info_after=info2))


def cmd_all144(b):
    info = b.info()
    print("INFO before:", info)
    payload = to_wire(audio(144), FMT, S)
    crc = zlib.crc32(payload)
    print(f"streaming all 144 clips: {len(payload):,} bytes, crc {crc:08x}, speed={SPEED}x ...")
    t = time.time()
    r = b.stream(payload, fs=FS, fmt=FMT, scale=S, feat=False, store="psram", max_bytes=len(payload), speed=SPEED)
    bd = r["board"]
    print(f"  took {time.time() - t:.1f} s; board: {bd}")
    c_psram = b.crc("psram")
    print("  CRC psram:", c_psram)
    t = time.time()
    sv = b.save()
    print(f"  SAVE: {sv}  ({time.time() - t:.1f} s)")
    c_flash = b.crc("flash")
    print("  CRC flash:", c_flash)
    info2 = b.info()
    print("INFO after:", info2)
    log("all144", dict(info_before=info, bytes=len(payload), crc_sent=f"{crc:08x}", board=bd,
                       crc_psram=c_psram, save=sv, crc_flash=c_flash, info_after=info2,
                       match_psram=c_psram.get("crc") == crc, match_flash=c_flash.get("crc") == crc))
    np.save(os.path.join(HERE, "sent_payload_crc.npy"), np.array([crc, len(payload)], dtype=np.int64))


def cmd_verify(b):
    """Run after unplugging and replugging the board."""
    crc_sent, n_sent = np.load(os.path.join(HERE, "sent_payload_crc.npy"))
    info = b.info()
    print("INFO after replug:", info)
    c_psram = b.crc("psram")
    c_flash = b.crc("flash")
    print("CRC psram:", c_psram)
    print("CRC flash:", c_flash)
    t = time.time()
    data = b.dump("flash")
    dt = time.time() - t
    crc_dump = zlib.crc32(data)
    ok = crc_dump == crc_sent and len(data) == n_sent
    print(f"DUMP flash: {len(data):,} bytes in {dt:.1f} s, crc {crc_dump:08x} vs sent {int(crc_sent):08x} -> {'MATCH' if ok else 'MISMATCH'}")
    log("verify_after_replug", dict(info=info, crc_psram=c_psram, crc_flash=c_flash, dump_bytes=len(data),
                                    dump_seconds=dt, crc_dump=f"{crc_dump:08x}", crc_sent=f"{int(crc_sent):08x}",
                                    match=bool(ok)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("what", choices=["sram", "psram", "all144", "verify"])
    ap.add_argument("--speed", type=float, default=SPEED,
                    help="x real time; USB is safe up to 8, COM at 921,600 baud up to ~2.8")
    a = ap.parse_args()
    SPEED = a.speed
    b = open_board(a.port)
    {"sram": cmd_sram, "psram": cmd_psram, "all144": cmd_all144, "verify": cmd_verify}[a.what](b)
    b.close()
