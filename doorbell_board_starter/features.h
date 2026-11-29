// features.h -- the board's feature pipeline, FAST version.  Team 19 (ByteCrew), Mission 3.
//
// Same maths and same outputs as the starter (README recipe):
//   frame -> Hann (symmetric, numpy.hanning) -> zero-pad to nfft -> |FFT|^2 / nfft
//   -> HTK mel triangles, 20 Hz .. fs/2 -> 10*log10(max(m,1e-10)) -> optional DCT-II (ortho)
//
// What we changed and why (starter: ~1.86 s per frame, budget 20 ms):
//  1. FFT instead of DFT. The starter's dft() runs nb x win = 257 x 480 = 123,360 inner steps and
//     calls cosf() AND sinf() in every one of them. A radix-2 FFT of 512 points needs only
//     (nfft/2) x log2(nfft) = 256 x 9 = 2,304 butterflies (and with trick 4 below: 128 x 8 = 1,024).
//  2. Twiddle-factor table. cos/sin of 2*pi*k/nfft are computed ONCE in begin() (in double, so they
//     are exact to float precision) and only looked up in compute(). No cosf/sinf per frame at all.
//  3. Bit-reversal table, also built once in begin().
//  4. Real-input trick. The input is real, so we pack it as nfft/2 complex numbers
//     (even samples = real part, odd samples = imaginary part), do ONE FFT of half the size, and
//     split the result. Half the work again.
//  5. Sparse mel filterbank. Each triangle covers only a few FFT bins (493 of 40 x 257 = 10,280
//     weights are non-zero), so we store only the non-zero run of each band.
// Pure C++, no Arduino calls, so it also compiles on a laptop for testing (see mission3/host_test.cpp).
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct FeatCfg {
  int fs = 16000, win = 480, hop = 320, nfft = 512, mels = 40, mfcc = 0;
};

class FeaturePipeline {
 public:
  FeatCfg c;
  bool ok = false;

  bool begin(const FeatCfg &cfg) {
    end();
    c = cfg;
    if (c.nfft < 16 || c.nfft > 2048 || (c.nfft & (c.nfft - 1)) || c.win > c.nfft || c.win < 2 ||
        c.hop < 1 || c.mels < 1 || c.mels > 128 || c.mfcc < 0 || c.mfcc > c.mels) return false;
    nb = c.nfft / 2 + 1;
    half = c.nfft / 2;
    window = alloc(c.win); zr = alloc(half); zi = alloc(half); pw = alloc(nb); melv = alloc(c.mels);
    twr = alloc(half); twi = alloc(half);                 // e^{-j 2 pi k / nfft}, k = 0 .. nfft/2-1
    rev = (uint16_t *)malloc(sizeof(uint16_t) * half);
    mstart = (uint16_t *)malloc(sizeof(uint16_t) * c.mels);
    mlen = (uint16_t *)malloc(sizeof(uint16_t) * c.mels);
    if (c.mfcc) dct = alloc((size_t)c.mfcc * c.mels);
    if (!window || !zr || !zi || !pw || !melv || !twr || !twi || !rev || !mstart || !mlen || (c.mfcc && !dct)) {
      end(); return false;
    }
    for (int n = 0; n < c.win; n++) window[n] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * n / (c.win - 1)));
    for (int k = 0; k < half; k++) {
      twr[k] = (float)cos(2.0 * M_PI * k / c.nfft);
      twi[k] = (float)-sin(2.0 * M_PI * k / c.nfft);
    }
    int bits = 0; while ((1 << bits) < half) bits++;
    for (int i = 0; i < half; i++) {
      int r = 0; for (int b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
      rev[i] = (uint16_t)r;
    }
    // HTK mel filterbank, stored sparsely: band m uses bins mstart[m] .. mstart[m]+mlen[m]-1
    auto hz2mel = [](double f) { return 2595.0 * log10(1.0 + f / 700.0); };
    auto mel2hz = [](double m) { return 700.0 * (pow(10.0, m / 2595.0) - 1.0); };
    double m0 = hz2mel(20.0), m1 = hz2mel(c.fs / 2.0);
    double *edge = (double *)malloc(sizeof(double) * (c.mels + 2));
    float *tmp = alloc(nb);
    size_t total = 0;
    for (int i = 0; i < c.mels + 2; i++) edge[i] = mel2hz(m0 + (m1 - m0) * i / (c.mels + 1));
    // first pass: count, second pass: fill
    for (int pass = 0; pass < 2; pass++) {
      size_t at = 0;
      for (int m = 0; m < c.mels; m++) {
        int first = -1, last = -1;
        for (int k = 0; k < nb; k++) {
          double f = (double)k * c.fs / c.nfft, lo = edge[m], ce = edge[m + 1], hi = edge[m + 2], w = 0;
          if (f > lo && f <= ce) w = (f - lo) / (ce - lo);
          else if (f > ce && f < hi) w = (hi - f) / (hi - ce);
          tmp[k] = (float)w;
          if (w > 0) { if (first < 0) first = k; last = k; }
        }
        if (first < 0) { first = 0; last = -1; }           // empty band (possible with very many mels)
        mstart[m] = (uint16_t)first; mlen[m] = (uint16_t)(last - first + 1);
        if (pass == 1) memcpy(melw + at, tmp + first, sizeof(float) * mlen[m]);
        at += mlen[m];
      }
      if (pass == 0) { total = at; melw = alloc(total ? total : 1); if (!melw) { free(edge); free(tmp); end(); return false; } }
    }
    nweights = total;
    free(edge); free(tmp);
    for (int q = 0; q < c.mfcc; q++)
      for (int m = 0; m < c.mels; m++)
        dct[(size_t)q * c.mels + m] = (float)((q == 0 ? sqrt(1.0 / c.mels) : sqrt(2.0 / c.mels)) *
                                              cos(M_PI * q * (2 * m + 1) / (2.0 * c.mels)));
    ok = true;
    return true;
  }

  int outSize() const { return c.mfcc ? c.mfcc : c.mels; }
  size_t melWeights() const { return nweights; }

  // frame: c.win float samples (already dequantised). out: outSize() floats.
  void compute(const float *frame, float *out) {
    // 1. window + pack the real signal as half-size complex: z[n] = x[2n] + j x[2n+1], zero-padded,
    //    written straight into bit-reversed order so the FFT can run in place.
    for (int n = 0; n < half; n++) {
      int i0 = 2 * n, i1 = 2 * n + 1;
      float a = i0 < c.win ? frame[i0] * window[i0] : 0.0f;
      float b = i1 < c.win ? frame[i1] * window[i1] : 0.0f;
      zr[rev[n]] = a; zi[rev[n]] = b;
    }
    // 2. iterative radix-2 FFT of length half (twiddles for length half = every 2nd entry of the table)
    for (int len = 2; len <= half; len <<= 1) {
      int step = c.nfft / len;                      // index stride into the nfft-point twiddle table
      int h = len >> 1;
      for (int s = 0; s < half; s += len) {
        for (int j = 0; j < h; j++) {
          float wr = twr[j * step], wi = twi[j * step];
          int p = s + j, q = p + h;
          float tr = zr[q] * wr - zi[q] * wi;
          float ti = zr[q] * wi + zi[q] * wr;
          zr[q] = zr[p] - tr; zi[q] = zi[p] - ti;
          zr[p] += tr;        zi[p] += ti;
        }
      }
    }
    // 3. split: X[k] = E[k] + W^k O[k], with E/O the spectra of the even/odd samples, then power
    const float inv = 1.0f / c.nfft;
    for (int k = 0; k <= half; k++) {
      int k1 = k % half, k2 = (half - k) % half;
      float ar = zr[k1], ai = zi[k1], br = zr[k2], bi = -zi[k2];   // Z[k] and conj(Z[N/2-k])
      float er = 0.5f * (ar + br), ei = 0.5f * (ai + bi);         // E[k]
      float orr = 0.5f * (ai - bi), oi = -0.5f * (ar - br);       // O[k] = (Z[k] - conj(Z[N/2-k])) / 2j
      float wr, wi;
      if (k < half) { wr = twr[k]; wi = twi[k]; } else { wr = -1.0f; wi = 0.0f; }   // W^(N/2) = -1
      float xr = er + (orr * wr - oi * wi);
      float xi = ei + (orr * wi + oi * wr);
      pw[k] = (xr * xr + xi * xi) * inv;
    }
    // 4. sparse mel bands + log
    const float *w = melw;
    for (int m = 0; m < c.mels; m++) {
      const float *p = pw + mstart[m];
      float s = 0;
      for (int k = 0; k < mlen[m]; k++) s += w[k] * p[k];
      w += mlen[m];
      melv[m] = 10.0f * log10f(s > 1e-10f ? s : 1e-10f);
    }
    if (!c.mfcc) { memcpy(out, melv, sizeof(float) * c.mels); return; }
    for (int q = 0; q < c.mfcc; q++) {
      const float *d = dct + (size_t)q * c.mels; float s = 0;
      for (int m = 0; m < c.mels; m++) s += d[m] * melv[m];
      out[q] = s;
    }
  }

  void end() {
    float **ps[] = {&window, &zr, &zi, &pw, &melw, &melv, &dct, &twr, &twi};
    for (auto p : ps) { free(*p); *p = nullptr; }
    free(rev); rev = nullptr; free(mstart); mstart = nullptr; free(mlen); mlen = nullptr;
    ok = false;
  }
  ~FeaturePipeline() { end(); }

 private:
  int nb = 0, half = 0;
  size_t nweights = 0;
  float *window = nullptr, *zr = nullptr, *zi = nullptr, *pw = nullptr, *melw = nullptr,
        *melv = nullptr, *dct = nullptr, *twr = nullptr, *twi = nullptr;
  uint16_t *rev = nullptr, *mstart = nullptr, *mlen = nullptr;

  static float *alloc(size_t n) { return (float *)malloc(sizeof(float) * n); }
};
