"""
features_np.py -- the laptop's log-mel / MFCC features.  Team 19 (ByteCrew), Mission 3.

Follows the README recipe exactly, so the board (features.h) and this file must agree:
  1. frame k = samples k*hop .. k*hop+win-1, whole frames only
  2. multiply by np.hanning(win)            (symmetric Hann)
  3. zero-pad to nfft, FFT, P[k] = |X[k]|^2 / nfft   for k = 0 .. nfft/2
  4. `mels` triangles, edges evenly spaced on mel = 2595 log10(1 + f/700), 20 Hz .. fs/2
  5. 10 log10(max(band, 1e-10))
  6. optional: orthonormal DCT-II, keep the first `mfcc` values

    from features_np import features, board_input
    F = features(x, fs=16000, win=480, hop=320, nfft=512, mels=40, mfcc=0)   # (frames, 40)
"""
import numpy as np


def hz2mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, float) / 700.0)


def mel2hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, float) / 2595.0) - 1.0)


def mel_filterbank(fs, nfft, mels, fmin=20.0):
    """(mels, nfft/2+1) matrix of triangle weights, same edge rules as features.h."""
    nb = nfft // 2 + 1
    edges = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fs / 2), mels + 2))
    f = np.arange(nb) * fs / nfft
    W = np.zeros((mels, nb))
    for m in range(mels):
        lo, ce, hi = edges[m], edges[m + 1], edges[m + 2]
        up = (f > lo) & (f <= ce)
        dn = (f > ce) & (f < hi)
        W[m, up] = (f[up] - lo) / (ce - lo)
        W[m, dn] = (hi - f[dn]) / (hi - ce)
    return W


def dct_matrix(mfcc, mels):
    """Orthonormal DCT-II rows 0..mfcc-1 (same as scipy.fft.dct(norm='ortho'))."""
    q = np.arange(mfcc)[:, None]
    m = np.arange(mels)[None, :]
    D = np.cos(np.pi * q * (2 * m + 1) / (2 * mels))
    D *= np.where(q == 0, np.sqrt(1 / mels), np.sqrt(2 / mels))
    return D


def frames_of(x, win, hop):
    n = 1 + (len(x) - win) // hop if len(x) >= win else 0
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return x[idx], hop * np.arange(n)


def features(x, fs=16000, win=480, hop=320, nfft=512, mels=40, mfcc=0, return_first=False):
    """Log-mel (or MFCC) features of a 1-D signal. Returns (frames, mels or mfcc)."""
    x = np.asarray(x, np.float64)
    fr, first = frames_of(x, win, hop)
    X = np.fft.rfft(fr * np.hanning(win), n=nfft, axis=1)
    P = np.abs(X) ** 2 / nfft
    E = P @ mel_filterbank(fs, nfft, mels).T
    L = 10 * np.log10(np.maximum(E, 1e-10))
    out = L @ dct_matrix(mfcc, mels).T if mfcc else L
    return (out, first) if return_first else out


def board_input(q, fmt="i16", S=1.0):
    """What the board computes features from: x = q * (1/qmax) * scale, in float32,
    exactly like pushSamples() in the sketch. Use this to compare board vs NumPy
    on the SAME quantised samples."""
    qmax_inv = np.float32(1.0 / (32767.0 if fmt == "i16" else 127.0))
    return (np.asarray(q).astype(np.float32) * qmax_inv) * np.float32(S)


if __name__ == "__main__":
    # sanity checks: a pure tone must land in the right mel band
    fs = 16000
    t = np.arange(fs) / fs
    for f0 in (300, 1000, 4000):
        F = features(np.sin(2 * np.pi * f0 * t) * 0.5, fs)
        band = int(np.argmax(F.mean(0)))
        edges = mel2hz(np.linspace(hz2mel(20), hz2mel(fs / 2), 42))
        print(f"{f0:5d} Hz tone -> loudest band {band:2d} (centre {edges[band + 1]:.0f} Hz)")
    W = mel_filterbank(16000, 512, 40)
    print("filterbank", W.shape, "non-zero weights per band:", (W > 0).sum(1).min(), "to", (W > 0).sum(1).max(),
          "of", W.shape[1], " total", int((W > 0).sum()))
    D = dct_matrix(13, 40)
    print("DCT orthonormal rows:", np.allclose(D @ D.T, np.eye(13)))
