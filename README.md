# Team 19 (ByteCrew): The Doorbell's Ears

AI255TBD Edge AI · Module 2 · Assignment 2: sensor data acquisition on an ESP32-S3-DevKitC-1 N16R8.
Team: Mayank Bajaj ([@mayank-bajaj-ai24](https://github.com/mayank-bajaj-ai24)), Gajera Kathan Jigneshkumar ([@Kathan1010](https://github.com/Kathan1010)), Aaditya Sharma.

The laptop plays the doorbell's microphone. The 144 team-19 clips are streamed to the board. The board stores the recording (PSRAM, then flash), computes 40 log-mel features as the sound arrives, and sends them back. Every packet and frame is accounted for.

## The submission

| What | Where |
|---|---|
| Single PDF (mission records 1-5, memo, LLM log, team reflection, data card) | [`reports/Team19_Assignment2_Doorbells_Ears.pdf`](reports/Team19_Assignment2_Doorbells_Ears.pdf) (also submitted through the form) |
| Board sketch (finished) | `doorbell_board_starter/doorbell_board_starter.ino`, `doorbell_board_starter/features.h`, `doorbell_board_starter/partitions.csv` |
| Dataset | `team19_dataset.npz` (7,199 frames × 40 log-mels, label, clip_id, first_sample, straddle) |
| Data card | `data_card.md` |
| Commitment memo | `commitment_memo.md` (also in the PDF) |
| Demo run used in the video | `demo_run.py` |
| Demo video (12:10; unplug 7:17, replug 7:24) | [Google Drive](https://drive.google.com/file/d/1Cf4nrnfm_ura8Qx2dMxIy7Fcvwp9sPW3/view?usp=sharing) |

## Our design in one line

16 kHz · anti-alias filter on · int16 · S = 0.75 · COM port at 921,600 baud in real time · PSRAM → SAVE to flash (LittleFS) · 30/20 ms, nfft 512, 40 log-mels on the board in 447 µs per frame · 0 packets lost · board vs laptop 0.004 dB.

## Arduino IDE settings (Tools)

Board **ESP32S3 Dev Module** · USB CDC On Boot **Enabled** · Flash Size **16MB (128Mb)** · PSRAM **OPI PSRAM** · Partition Scheme **Custom** (uses `doorbell_board_starter/partitions.csv`) · everything else default.
Same as an `arduino-cli` board string: `esp32:esp32:esp32s3:CDCOnBoot=cdc,FlashSize=16M,PSRAM=opi,PartitionScheme=custom` (esp32 core 3.3.12).

## Running it

```bash
pip install numpy pyserial matplotlib
# put the course file speech_pool.npz next to team_audio.py (not in this repo: it is the instructor's)
python board_link.py ports
python demo_run.py --port COM9          # the whole demo: info, stream 144 clips, summary, SAVE, unplug, dump+CRC, dataset
```

## Code by mission

| Folder | What it does |
|---|---|
| `mission1/` | `mission1_pipe.py`: bytes/s vs baud, packet size, real-time table, USB speed sweep; `mission1_plots.py` |
| `mission2/` | `quant.py`: quantise/pack/unpack/SQNR; `mission2_signal.py`: aliasing and SQNR; `mission2_storage.py`: SRAM/PSRAM/flash/power-cut test |
| `mission3/` | `features_np.py`: NumPy log-mel/MFCC; `features_fast.h` (= the board's features.h); `features_starter.h`; `host_test.cpp` + `host_compare.py`: board C++ tested on the laptop; `mission3_board.py`, `mission3_plots.py` |
| `mission4/` | `mission4.py`: predict / run / account / speedtest / dataset; `mission4_plots.py` (label shift) |
| `mission5/` | `mission5.py`: board runs for int8 / 8 kHz, laptop-vs-board differences, heat maps, nearest-centroid classifier |

Raw board outputs of mission 4/5 runs (`*.npz`) are not committed; each script re-creates them, and every number used in our PDF is in the committed `*.json` result files.

`team_audio.py` comes from the course template and is unchanged. We changed `board_link.py` in two small places, each marked "team 19": the SAVE timeout, and `spp=` in the STREAM command.
