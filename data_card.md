# Data card: Team 19 doorbell log-mel dataset (`team19_dataset.npz`)

**Source.** 144 one-second clips for team 19 (ByteCrew) from `team_audio.py` (`speech_pool.npz`): 24 each of `on`, `off`, `stop`, `go`, `_unknown` (other words) and `_silence`. The words are speech-synthesiser voices (male/female, several accents), mixed into team 19's "room": mains hum at 50 Hz, a power-supply whine at 6,834 Hz and background noise. Clips were streamed back to back in `clip_list(19)` order (clip 0 first, clip 143 last).

**How the features were made.** The laptop played the microphone: 16 kHz, anti-alias filter on, int16, scale S = 0.75, 320 samples per packet, real time (`speed=1`), COM port at 921,600 baud. The **ESP32-S3 computed the features itself** as the sound arrived: window 480 samples (30 ms), hop 320 (20 ms), symmetric Hann, nfft 512, 40 HTK mel bands from 20 Hz to 8 kHz, 10·log10(max(band, 1e-10)) in dB. Board firmware: our fast `features.h` and the Mission 4 sequence-number fix.

**Contents.** 7,199 frames, one row per frame:
`features` (7199 × 40, float32, dB, range about −71 to +6), `label` (class name), `label_index` (0–5 in `classes`), `clip_id` (0–143), `first_sample` (index of the frame's first sample in the 2,304,000-sample stream), `straddle` (True if the frame spans two clips), `settings` (JSON of every setting above).

**Frames per class.** `on` 1,200 · `off` 1,200 · `stop` 1,200 · `go` 1,200 · `_unknown` 1,200 · `_silence` 1,199 (the stream's last clip has no frame starting at its last hop). Clean frames (not straddling): 1,176 per class = 49 per clip, 7,056 in total.

**Labelling rule.** A frame gets the label of the clip that contains its **first sample** (`first_sample // 16000`). The 143 frames that start in one clip and end in the next (frame 50 of every clip: samples 15,680–16,159) are **kept but flagged** `straddle=True`: 2/3 of their samples belong to the labelled clip and 1/3 to the next. Use `~straddle` for training and testing.

**What was lost, and how we know.** Nothing. The board accepted 7,201 of 7,201 packets (7,200 data + END), with 0 sequence gaps, 0 bad CRCs, 0 UART errors and 0 duplicates, and it received 2,304,000 of 2,304,000 samples. All 7,199 of the 7,199 expected feature frames came back, with 0 bad CRCs, and every `first_sample` lies on the 320-sample grid. Each frame matches NumPy run on the same quantised samples to within 0.0002 dB. The raw recording (4,608,000 bytes) was also saved to flash; its CRC `22121e22` equals the CRC of what we sent. Our accounting was tested by deliberately dropping packets 10, 11 and 200. The board reported `seq_gaps=3` and `gap_at=10+2,200+1`. It skipped exactly the 5 frames that overlap the lost audio and kept the correct positions for all the others.

**Known problems.**
- Each class comes from only 24 clips and a limited set of synthetic voices. Frames from the same clip are strongly correlated (49 per clip), so **split by `clip_id`, never by frame**.
- The 6,834 Hz whine is present in every frame (around band 38), and so is the hum (band 0). A model could learn "room" rather than words.
- The clips were streamed in class order, so classes form contiguous blocks in time.
- Features are float32 values computed on the board from int16 audio with S = 0.75. A louder sound than any in these clips (peak above 0.75) would clip.
- `_silence` has one frame fewer than the other classes.

**Do not use it for:**
- judging real-world accuracy on human speakers or other rooms;
- speaker identification;
- anything that needs the raw audio (only features are stored here; the audio is on the board's flash and comes from `team_audio.py`);
- comparing results with other teams, whose voices and rooms are different.
