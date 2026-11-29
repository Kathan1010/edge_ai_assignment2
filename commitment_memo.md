# Commitment memo: the doorbell's ears (Team 19, ByteCrew)

**To:** the client · **From:** Team 19 (Mayank Bajaj, Gajera Kathan Jigneshkumar, Aaditya Sharma) · **Date:** 29 November 2026

We commit to the design below. Every number was measured on our ESP32-S3-DevKitC-1 N16R8 with our team's 144 clips.

**Sampling, filter, format, scale.**
- 16 kHz sampling, with the anti-alias low-pass filter **before** the ADC.
- int16 samples with a fixed scale **S = 0.75**.
- Why 16 kHz: it keeps speech up to 8 kHz.
- Why the filter: without it, the power-supply whine at 6,834 Hz folds to 1,166 Hz at 8 kHz sampling. That fake tone cut a classifier's accuracy from 63% to 26% (chance is 17%).
- What int16 buys: an SQNR of 81 dB on words and 74 dB on silence. int8 costs 9 to 22 accuracy points.
- How S is chosen before the doorbell hears anything: it is fixed in the firmware at installation. It is set from a calibration recording, as the loudest expected level plus headroom. Our loudest sample in 144 clips was 0.73.

**Port, speed and margin.** We use the COM (UART) port at 921,600 baud, streaming in real time.
- The link carries 92 kB/s against the 32.7 kB/s we need (audio plus packet headers). That is a **2.8× margin**.
- If pushed too hard, this port gets late but never loses data.
- The USB port has more headroom (zero loss up to 6× real time), but it *drops* data above about 8×. It needs a paced sender.

**Where the recording lives.**
- While streaming, the recording goes to PSRAM. After the stream, `SAVE` copies it to flash as `/rec.bin` on LittleFS.
- 144 s of audio = **4,608,000 bytes**, saved in 10.2 s. It survived unplugging: the CRC `22121e22` matched before and after.
- Tools settings: Flash Size **16MB**, PSRAM **OPI PSRAM**, Partition Scheme **Custom** (our `partitions.csv`: 3 MB app plus 12.9 MB LittleFS), USB CDC On Boot Enabled.
- Room left: **8.87 MB** (about 277 s more).

**Features.**
- Settings: 30 ms window, 20 ms hop, nfft 512, 40 log-mel bands from 20 Hz to 8 kHz. Computed on the board.
- Compute: **447 µs per frame** (worst 502 µs) against a **20 ms budget**, i.e. 2.2% of the CPU. That is 4,159× faster than the starter code, which could not keep up.
- Sent back: **9,050 bytes/s** (3,650 B/s if we switch to 13 MFCCs).

**What was lost, and how we know.** Nothing.
- 7,201 of 7,201 packets arrived. There were 0 sequence gaps, 0 CRC errors and 0 UART errors.
- 2,304,000 of 2,304,000 samples and 7,199 of 7,199 feature frames came through.
- Every frame matches a laptop reference computed from the same samples to within 0.0002 dB.
- We proved the counting works by dropping packets 10, 11 and 200 on purpose. The board reported exactly those three.
- We fixed the firmware so that a lost packet can no longer shift the labels of the frames after it. Before the fix, 425 frames would have carried the wrong label.

**Laptop vs board.**
- Our board features differ from features computed on the laptop from the original float audio by **0.004 dB on average and 0.1 dB at worst**.
- A classifier trained on laptop features scores **72.8% ± 5.3%** on laptop features and **exactly the same** on board features, over 50 train/test splits.
- **The difference does not matter** with this design. It would matter with int8 or without the filter.

**The one thing most likely to break this design.** A sound louder than S = 0.75: a shout, a slammed door, or a more sensitive microphone. Our loudest test sample was only 2.5% below S. Clipped words change the features in the same way our int8 S = 0.25 test did, which cost 22 accuracy points. Before deployment, S must be re-calibrated on the real microphone at the real door, with headroom.
