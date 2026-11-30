// host_test.cpp -- run the board's feature code on the laptop.  Team 19, Mission 3.
// Build: g++ -O2 -o host_test host_test.cpp
// Usage: host_test <starter|fast> in.f32 out.f32 fs win hop nfft mels mfcc
// Reads float32 samples, writes float32 features (frames x out), prints time per frame.
#define _USE_MATH_DEFINES
#include <math.h>      // system headers first, so they are not pulled into the namespaces below
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
namespace starter {
#include "features_starter.h"
}
namespace fast {
#include "../doorbell_board_starter/features.h"   // our fast version, the one on the board
}

template <class PIPE, class CFG>
int run(const char *in, const char *outp, int fs, int win, int hop, int nfft, int mels, int mfcc) {
  FILE *f = fopen(in, "rb");
  if (!f) return 1;
  std::vector<float> x;
  float v;
  while (fread(&v, 4, 1, f) == 1) x.push_back(v);
  fclose(f);
  CFG c; c.fs = fs; c.win = win; c.hop = hop; c.nfft = nfft; c.mels = mels; c.mfcc = mfcc;
  PIPE p;
  if (!p.begin(c)) { printf("bad config\n"); return 2; }
  int dim = p.outSize();
  FILE *o = fopen(outp, "wb");
  std::vector<float> out(dim);
  int frames = 0;
  auto t0 = std::chrono::high_resolution_clock::now();
  for (size_t s = 0; s + win <= x.size(); s += hop) {
    p.compute(&x[s], out.data());
    fwrite(out.data(), 4, dim, o);
    frames++;
  }
  auto t1 = std::chrono::high_resolution_clock::now();
  fclose(o);
  double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / frames;
  printf("%d frames, %.2f us per frame on the laptop\n", frames, us);
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 10) { printf("usage: host_test <starter|fast> in out fs win hop nfft mels mfcc\n"); return 1; }
  int a[6];                                   // fs win hop nfft mels mfcc
  for (int i = 0; i < 6; i++) a[i] = atoi(argv[4 + i]);
  if (!strcmp(argv[1], "starter"))
    return run<starter::FeaturePipeline, starter::FeatCfg>(argv[2], argv[3], a[0], a[1], a[2], a[3], a[4], a[5]);
  return run<fast::FeaturePipeline, fast::FeatCfg>(argv[2], argv[3], a[0], a[1], a[2], a[3], a[4], a[5]);
}
