"""
Mission 4 -- nothing lost.  Team 19 (ByteCrew).

    python mission4/mission4.py predict
    python mission4/mission4.py --port COM10 --tag full    run                    # all 144 clips, speed=1, store psram
    python mission4/mission4.py --port COM10 --tag skip    run --skip 10 11 200   # deliberately drop 3 packets
    python mission4/mission4.py account --tag skip                                # loss accounting for a saved run
    python mission4/mission4.py --port COM9  --tag com     speedtest              # fastest zero-loss speed
    python mission4/mission4.py dataset --tag full                                # label frames -> team19_dataset.npz

Format everywhere: 16 kHz, anti-alias on, int16, S = 0.75; win 480, hop 320, nfft 512, 40 log-mels;
320 samples per packet. Clips are streamed back to back in clip_list() order.
Each run is saved as mission4/run_<tag>.npz (features, first_sample, frame numbers, compute_us, lag)
plus mission4/run_<tag>.json (counts and the board summary).
"""
import argparse
import json
import os
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "mission2"), os.path.join(ROOT, "mission3")]
from board_link import Board                      # noqa: E402
from team_audio import CLASSES, clip_list, get_clip   # noqa: E402
from quant import quantise, pack                  # noqa: E402
from features_np import features, board_input     # noqa: E402

TEAM, FS, FMT, S = 19, 16000, "i16", 0.75
WIN, HOP, NFFT, MELS, SPP = 480, 320, 512, 40, 320
CLIPS = clip_list(TEAM)
CLIP_LEN = FS                                      # every clip is exactly 1 s


def all_codes(n_clips=144):
    x = np.concatenate([get_clip(TEAM, c, fs=FS, antialias=True) for c, _ in CLIPS[:n_clips]])
    return quantise(x, FMT, S)


def predict(n_clips=144):
    n = n_clips * CLIP_LEN
    packets = -(-n // SPP)
    frames = 1 + (n - WIN) // HOP
    starts = np.arange(frames) * HOP
    straddle = (starts // CLIP_LEN) != ((starts + WIN - 1) // CLIP_LEN)
    return dict(samples=n, data_packets=packets, packets_with_end=packets + 1, feature_frames=frames,
                clean_frames=int((~straddle).sum()), straddling_frames=int(straddle.sum()),
                clean_per_clip=int((~straddle).sum()) // n_clips,
                bytes=n * 2, seconds_at_speed1=n / FS, feature_bytes_back=frames * (9 + 8 + 4 * MELS + 4))


def open_board(port):
    b = Board(port, timeout=5.0)
    b.ser.write(b"\n"); time.sleep(0.05); b.ser.reset_input_buffer()
    return b


def save_run(tag, r, extra):
    np.savez(os.path.join(HERE, f"run_{tag}.npz"), features=r["features"], first_sample=r["first_sample"],
             frame_numbers=r["frame_numbers"], compute_us=r["compute_us"], lag_s=r["lag_s"])
    meta = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()
            if k not in ("features", "first_sample", "frame_numbers", "compute_us", "lag_s")}
    meta.update(extra)
    json.dump(meta, open(os.path.join(HERE, f"run_{tag}.json"), "w"), indent=1, default=int)


def cmd_run(port, tag, skip, speed, store, n_clips):
    q = all_codes(n_clips)
    payload = pack(q, FMT)
    b = open_board(port)
    print(f"streaming {n_clips} clips ({len(payload):,} B) speed={speed} skip={skip} store={store} ...", flush=True)
    t = time.time()
    r = b.stream(payload, fs=FS, fmt=FMT, scale=S, win=WIN, hop=HOP, nfft=NFFT, mels=MELS, feat=True,
                 store=store, max_bytes=len(payload), speed=speed, samples_per_packet=SPP, skip=tuple(skip))
    wall = time.time() - t
    extra = dict(tag=tag, skip=skip, speed=speed, store=store, n_clips=n_clips, wall_s=wall,
                 crc_sent=f"{zlib.crc32(payload):08x}", port=port)
    if store != "none":
        extra["crc_store"] = b.crc(store)
    b.close()
    save_run(tag, r, extra)
    print(f"done in {wall:.1f} s; board summary: {r['board']}")
    account(tag)


def lost_ranges_from_skip(skip, n_samples):
    """Sample ranges [a, b) that were deliberately not sent."""
    return [(k * SPP, min((k + 1) * SPP, n_samples)) for k in sorted(skip)]


def account(tag):
    meta = json.load(open(os.path.join(HERE, f"run_{tag}.json")))
    d = np.load(os.path.join(HERE, f"run_{tag}.npz"))
    bd = meta["board"] or {}
    n = meta["n_clips"] * CLIP_LEN
    pr = predict(meta["n_clips"])
    skip = meta["skip"]
    first = d["first_sample"]
    rows = [
        ("data packets the laptop sent", pr["data_packets"] - len(skip), meta["packets_sent"]),
        ("packets the board accepted (incl. END)", pr["packets_with_end"] - len(skip), bd.get("frames_ok")),
        ("seq_gaps (missing sequence numbers)", len(skip), bd.get("seq_gaps")),
        ("bad_crc (damaged packets)", 0, bd.get("bad_crc")),
        ("uart_errors", 0, bd.get("uart_errors")),
        ("samples the board received", n - len(skip) * SPP, bd.get("samples")),
        ("feature frames expected (no loss)", pr["feature_frames"], meta["expected_features"]),
        ("feature frames received", None, len(first)),
        ("bad CRC on the way back", 0, meta["bad_crc_back"]),
    ]
    print(f"\n== accounting for run '{tag}' (skip={skip}) ==")
    print(f"  {'quantity':42s} {'predicted':>10s} {'measured':>10s}")
    for name, p, m in rows:
        print(f"  {name:42s} {'' if p is None else p:>10} {m:>10}")
    if "gap_at" in bd:
        print("  board's own gap list (seq+count):", bd["gap_at"])
    # are the feature frames on the right sample grid?
    on_grid = bool(np.all(first % HOP == 0))
    exp_first = np.arange(pr["feature_frames"]) * HOP
    lost = lost_ranges_from_skip(skip, n)
    hit = np.zeros(len(exp_first), bool)
    for a, b_ in lost:
        hit |= (exp_first < b_) & (exp_first + WIN > a)
    should_exist = exp_first[~hit]
    present = np.isin(should_exist, first)
    extra_frames = np.setdiff1d(first, should_exist)
    print(f"  frames that overlap a lost packet: {int(hit.sum())} -> frames we should get: {len(should_exist)}")
    print(f"  of those, received with the right first_sample: {int(present.sum())}; "
          f"frames with an unexpected first_sample: {len(extra_frames)}; all on the hop grid: {on_grid}")
    # first_sample around each gap
    for a, b_ in lost:
        i = int(np.searchsorted(first, a - WIN))
        seg = first[max(0, i - 1): i + 4].tolist()
        print(f"  around lost samples {a}..{b_ - 1}: first_sample = {seg}")
    # compare with NumPy on the same quantised samples (where first_sample says the frame is)
    q = all_codes(meta["n_clips"])
    F, f0 = features(board_input(q, FMT, S), FS, WIN, HOP, NFFT, MELS, 0, return_first=True)
    pos = {int(v): i for i, v in enumerate(f0)}
    idx = np.array([pos.get(int(v), -1) for v in first])
    ok = idx >= 0
    diff = np.abs(d["features"][ok] - F[idx[ok]])
    bad = int((diff.max(1) > 0.05).sum())
    print(f"  board vs NumPy at the board's first_sample: max {diff.max():.3f} dB; frames off by > 0.05 dB: {bad} of {ok.sum()}")
    res = dict(rows=[(r_[0], r_[1], r_[2]) for r_ in rows], frames_overlapping_lost=int(hit.sum()),
               frames_should_exist=len(should_exist), frames_present_correct=int(present.sum()),
               frames_unexpected=len(extra_frames), on_grid=on_grid, max_diff_db=float(diff.max()),
               frames_over_005=bad, gap_at=bd.get("gap_at"),
               around_gaps={f"{a}-{b_ - 1}": first[max(0, int(np.searchsorted(first, a - WIN)) - 1):
                                                   int(np.searchsorted(first, a - WIN)) + 4].tolist() for a, b_ in lost})
    meta["accounting"] = res
    json.dump(meta, open(os.path.join(HERE, f"run_{tag}.json"), "w"), indent=1, default=int)


def cmd_speedtest(port, tag, bauds):
    """Raise speed until data goes missing. Features on, 6 s of audio per run."""
    q = all_codes(6)
    payload = pack(q, FMT)
    out = []
    b = open_board(port)
    for baud in bauds:
        if baud:
            b.set_baud(baud)
        for speed in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12):
            r = b.stream(payload, fs=FS, fmt=FMT, scale=S, win=WIN, hop=HOP, nfft=NFFT, mels=MELS, feat=True,
                         store="none", speed=speed, samples_per_packet=SPP)
            bd = r["board"] or {}
            lost = len(q) - bd.get("samples", 0)
            late = bd.get("ms", 0) / 1000 > r["audio_seconds"] / speed * 1.15
            o = dict(baud=baud, speed=speed, lost_samples=lost, seq_gaps=bd.get("seq_gaps"), bad_crc=bd.get("bad_crc"),
                     uart_errors=bd.get("uart_errors"), lost_features=r["lost_features"], board_s=bd.get("ms", 0) / 1000,
                     target_s=r["audio_seconds"] / speed, late=bool(late),
                     zero_loss=(lost == 0 and not bd.get("seq_gaps") and not bd.get("bad_crc") and r["lost_features"] == 0))
            out.append(o)
            print(f"  baud={baud} speed={speed:>4}x: lost samples {lost}, gaps {o['seq_gaps']}, bad_crc {o['bad_crc']}, "
                  f"uart_err {o['uart_errors']}, lost features {o['lost_features']}, board took {o['board_s']:.2f} s "
                  f"(target {o['target_s']:.2f} s){' LATE' if late else ''}", flush=True)
            if not o["zero_loss"] or late:
                break
    if bauds and bauds[-1]:
        b.set_baud(921600)
    b.close()
    p = os.path.join(HERE, "speedtest.json")
    allr = json.load(open(p)) if os.path.exists(p) else {}
    allr[tag] = out
    json.dump(allr, open(p, "w"), indent=1)


def cmd_dataset(tag):
    meta = json.load(open(os.path.join(HERE, f"run_{tag}.json")))
    d = np.load(os.path.join(HERE, f"run_{tag}.npz"))
    first = d["first_sample"].astype(np.int64)
    clip_ids = np.array([c for c, _ in CLIPS[:meta["n_clips"]]])
    labels = np.array([lab for _, lab in CLIPS[:meta["n_clips"]]])
    start_clip = first // CLIP_LEN
    end_clip = (first + WIN - 1) // CLIP_LEN
    straddle = start_clip != end_clip
    # label = the clip that owns the frame's FIRST sample; straddling frames are kept but flagged
    lab = labels[start_clip]
    lab_idx = np.array([CLASSES.index(l) for l in lab])
    out = os.path.join(ROOT, "team19_dataset.npz")
    np.savez_compressed(out, features=d["features"].astype(np.float32), label=lab, label_index=lab_idx,
                        clip_id=clip_ids[start_clip], first_sample=first, straddle=straddle,
                        classes=np.array(CLASSES),
                        settings=json.dumps(dict(team=TEAM, fs=FS, antialias=True, fmt=FMT, scale=S, win=WIN, hop=HOP,
                                                 nfft=NFFT, mels=MELS, mfcc=0, samples_per_packet=SPP,
                                                 speed=meta["speed"], port=meta["port"], source_run=tag)))
    counts = {c: dict(all=int((lab == c).sum()), clean=int(((lab == c) & ~straddle).sum())) for c in CLASSES}
    summary = dict(frames=len(first), straddling=int(straddle.sum()), clean=int((~straddle).sum()),
                   per_class=counts, clips=int(len(np.unique(clip_ids[start_clip]))), file=out,
                   bytes=os.path.getsize(out))
    json.dump(summary, open(os.path.join(HERE, "dataset_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["predict", "run", "account", "speedtest", "dataset"])
    ap.add_argument("--port")
    ap.add_argument("--tag", default="full")
    ap.add_argument("--skip", type=int, nargs="*", default=[])
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--store", default="psram")
    ap.add_argument("--clips", type=int, default=144)
    ap.add_argument("--bauds", type=int, nargs="*", default=[0])
    a = ap.parse_args()
    if a.what == "predict":
        print(json.dumps(predict(a.clips), indent=1))
    elif a.what == "run":
        cmd_run(a.port, a.tag, a.skip, a.speed, a.store, a.clips)
    elif a.what == "account":
        account(a.tag)
    elif a.what == "speedtest":
        cmd_speedtest(a.port, a.tag, a.bauds)
    else:
        cmd_dataset(a.tag)
