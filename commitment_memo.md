# Commitment memo

To: the client. From: Team 19 (ByteCrew). Date: 29 November 2026.

We commit to the design below. Every number was measured on our ESP32-S3-DevKitC-1 N16R8 with our team's 144 clips.

**Sampling rate, filter, format and scale.** 16 kHz, with the anti-alias filter before sampling, int16 samples and a fixed scale S = 0.75. At 16 kHz speech up to 8 kHz is kept. Without the filter the power-supply whine at 6,834 Hz folds to 1,166 Hz, which dropped a classifier from 63% to 26%. int16 gives 81 dB SQNR on words and 74 dB on silence; int8 would cost 9 to 22 accuracy points. The doorbell cannot choose S after hearing a sound, so S is fixed in the firmware from a calibration recording made at installation, set to the loudest expected level plus headroom. Our loudest sample in all 144 clips was 0.73.

**Port, speed and margin.** The COM (UART) port at 921,600 baud, streaming in real time. The link carries 92 kB/s and we need 32.7 kB/s including packet headers, a margin of 2.8 times. When pushed too hard this port becomes late but never loses data. The USB port has more headroom (no loss up to 6 times real time) but drops data when the sender is too fast.

**Where the recording lives.** In PSRAM while streaming; afterwards SAVE copies it to flash as /rec.bin on LittleFS. 144 s of audio is 4,608,000 bytes and is saved in about 10 s. It survived unplugging: the CRC (22121e22) was the same before and after. Tools settings: Flash Size 16MB, PSRAM OPI PSRAM, Partition Scheme Custom (our partitions.csv: 3 MB app and 12.9 MB LittleFS), USB CDC On Boot Enabled. Room left: 8.87 MB, about 277 s more audio.

**Features.** 30 ms window, 20 ms hop, 512-point FFT and 40 log-mel bands from 20 Hz to 8 kHz, computed on the board in 447 us per frame (worst 502 us) against a 20 ms budget, which is 2.2% of the CPU. The board sends back 9,050 bytes per second (3,650 with 13 MFCCs).

**What was lost, and how we know.** Nothing. 7,201 of 7,201 packets arrived with no sequence gaps, CRC errors or UART errors; 2,304,000 of 2,304,000 samples and 7,199 of 7,199 feature frames came through, each within 0.0002 dB of a laptop reference computed from the same samples. Dropping packets 10, 11 and 200 on purpose showed that the board reports exactly those packets, and after our firmware fix a lost packet no longer shifts the labels of later frames.

**Laptop against board.** Our board features differ from features computed on the laptop from the original audio by 0.004 dB on average and 0.1 dB at most. A classifier trained on laptop features scores 72.8% on laptop features and exactly the same on board features (50 train/test splits), so the difference does not matter with this design. It would matter with int8 or without the filter.

**Most likely to break the design.** A sound louder than S = 0.75, such as a shout, a slammed door or a more sensitive microphone. Our loudest test sample was only 2.5% below S. Clipping changes the features in the same way as our int8 test with S = 0.25, which cost 22 accuracy points, so S must be re-calibrated on the real microphone at the real door.
