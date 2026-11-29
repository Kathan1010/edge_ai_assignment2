"""
quant.py -- quantise / dequantise / pack / unpack.  Team 19 (ByteCrew), Mission 2.

The README's rule, for b bits and scale S:
    q    = clip(round(x / S * (2**(b-1) - 1)), -2**(b-1), 2**(b-1) - 1)
    xhat = q * S / (2**(b-1) - 1)

S is the input level that maps to full scale. S = 1 means "x = 1.0 is the
loudest value". A smaller S uses more of the integer range for quiet sounds
(finer steps) but anything louder than S gets clipped.

The board does exactly the inverse: x = q * scale / qmax (see pushSamples() in
the sketch, with qmaxInv = 1/32767 or 1/127), so the board and laptop agree as
long as we send the same S in the STREAM command.
"""
import numpy as np

BITS = {"i16": 16, "i8": 8}
DTYPE = {"i16": "<i2", "i8": np.int8, "f32": "<f4"}
BYTES = {"f32": 4, "i16": 2, "i8": 1}


def qmax(fmt):
    return 2 ** (BITS[fmt] - 1) - 1


def quantise(x, fmt="i16", S=1.0):
    """float samples -> integer codes (as int32 so nothing overflows before packing)."""
    if fmt == "f32":
        return np.asarray(x, dtype=np.float32)
    b = BITS[fmt]
    q = np.round(np.asarray(x, dtype=np.float64) / S * qmax(fmt))
    return np.clip(q, -2 ** (b - 1), 2 ** (b - 1) - 1).astype(np.int32)


def dequantise(q, fmt="i16", S=1.0):
    """integer codes -> float samples, exactly as the board does it."""
    if fmt == "f32":
        return np.asarray(q, dtype=np.float32)
    return (np.asarray(q, dtype=np.float64) * S / qmax(fmt)).astype(np.float32)


def pack(q, fmt="i16"):
    """codes -> little-endian bytes for the wire."""
    return np.asarray(q).astype(DTYPE[fmt]).tobytes()


def unpack(buf, fmt="i16"):
    """bytes from the wire (or from DUMP) -> codes."""
    return np.frombuffer(buf, dtype=DTYPE[fmt])


def to_wire(x, fmt="i16", S=1.0):
    """float audio -> bytes, in one call."""
    return pack(quantise(x, fmt, S), fmt)


def sqnr_db(x, xhat):
    """10 log10( signal power / error power )."""
    x = np.asarray(x, np.float64)
    e = x - np.asarray(xhat, np.float64)
    return 10 * np.log10(np.sum(x ** 2) / max(np.sum(e ** 2), 1e-30))


def clip_fraction(x, S):
    """Fraction of samples louder than S (they will be clipped)."""
    return float(np.mean(np.abs(x) > S))


if __name__ == "__main__":
    # self-test: round trips and edge cases
    x = np.array([0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 1e-5], np.float32)
    for fmt in ("i16", "i8"):
        q = quantise(x, fmt)
        assert np.array_equal(unpack(pack(q, fmt), fmt), q), "pack/unpack round trip failed"
        print(fmt, "codes:", q.tolist())
        print(fmt, "back :", np.round(dequantise(q, fmt), 5).tolist())
    q = quantise(x, "i8", S=0.25)
    print("i8 S=0.25 codes:", q.tolist(), "(0.5 and up are clipped to 127)")
    print("f32 round trip ok:", np.array_equal(unpack(pack(quantise(x, "f32"), "f32"), "f32"), x))
